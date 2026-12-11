"""Implementation of a Kodi inteface."""

import aiohttp
import urllib

import asyncio
import base64
import functools
import inspect
import logging
import math
from collections.abc import Callable
from typing import Any, cast
import jsonrpc_base
import jsonrpc_async
import jsonrpc_websocket
import os
import re

_STREAM_INFO_PROPERTIES = [
    "currentvideostream",
    "videostreams",
    "currentaudiostream",
    "audiostreams",
]

_STREAM_INFO_LABELS = [
    "VideoPlayer.HdrType",
    "VideoPlayer.HdrDetail",
    "VideoPlayer.VideoResolution",
    "VideoPlayer.VideoAspect",
    "System.SupportedHDRTypes",
    "System.ScreenResolution",
    "System.ScreenWidth",
    "System.ScreenHeight",
    "Player.Filename",
    "Player.Folderpath",
]

# Cover art embedded in a container shows up as a video stream with these codecs.
_COVER_ART_CODECS = ("mjpeg", "png")

# Release tags in file names. A tag starts after anything but a letter or digit
# and ends before one, except "HDR10+", which ends with the plus sign.
_HDR_HINT_PATTERNS = (
    ("dolbyvision", r"(?:dovi|dv|dolby[ ._-]?vision)(?![a-z0-9])"),
    ("hdr10plus", r"hdr10(?:(?:plus|p)(?![a-z0-9])|\+)"),
    ("hdr10", r"hdr(?:10)?(?![a-z0-9+])"),
    ("hlg", r"hlg(?![a-z0-9])"),
)
_HDR_HINTS = tuple(
    (hint, re.compile(r"(?<![a-z0-9])" + pattern, re.IGNORECASE))
    for hint, pattern in _HDR_HINT_PATTERNS
)


def _hdr_hints(filename: str | None, folderpath: str | None) -> list[str]:
    """Return the HDR formats named in a file name or in its folder name.

    Kodi 21 reports HDR10+ as hdr10 and does not report the HDR10 base layer
    of a Dolby Vision stream, but release names usually contain both. The
    extension is ignored, so a raw DV camera file (.dv) gives no hint. Only
    the folder that holds the file counts, and none for a plugin source.
    """
    name = os.path.splitext(filename or "")[0]
    folder = ""
    if folderpath and not folderpath.startswith("plugin://"):
        folder = re.split(r"[\\/]", folderpath.rstrip("\\/"))[-1]
    return [
        hint
        for hint, pattern in _HDR_HINTS
        if pattern.search(name) or pattern.search(folder)
    ]


_LOGGER = logging.getLogger(__name__)

NotificationCallback = Callable[[str, Any], Any]
DisconnectCallback = Callable[[BaseException | None], Any]


def get_kodi_connection(
    host: str,
    port: int,
    ws_port: int | None,
    username: str | None,
    password: str | None,
    ssl: bool = False,
    timeout: float | None = 5,
    session: aiohttp.ClientSession | None = None,
) -> "KodiHTTPConnection | KodiWSConnection":
    """Returns a Kodi connection."""
    if ws_port is None:
        return KodiHTTPConnection(host, port, username, password, ssl, timeout, session)
    else:
        return KodiWSConnection(
            host, port, ws_port, username, password, ssl, timeout, session
        )


def _url_host(host: str) -> str:
    """Return a host formatted for use in a URL.

    Bare IPv6 literals must be bracketed in URLs (RFC 3986 section 3.2.2),
    otherwise their colons are parsed as port separators.
    """
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _basic_auth_header(username: str, password: str) -> str:
    """Return the value of an HTTP Basic Authorization header.

    The credentials are encoded as UTF-8, which is how Kodi compares them.
    """
    if ":" in username:
        raise ValueError('A ":" is not allowed in the username (RFC 7617)')
    credentials = f"{username}:{password}".encode("utf-8")
    return "Basic " + base64.b64encode(credentials).decode("ascii")


def is_error_response(error: jsonrpc_base.jsonrpc.ProtocolError) -> bool:
    """Return whether Kodi answered the request with a JSON-RPC error object."""
    return len(error.args) == 3 and isinstance(error.args[2].get("error"), dict)


def is_unauthorized(error: jsonrpc_base.jsonrpc.TransportError) -> bool:
    """Return whether the web server rejected the request with HTTP 401."""
    # jsonrpc_async reports a non-200 reply as "...: HTTP <status> <reason>",
    # unless raise_for_status makes aiohttp raise the 401 itself
    wrapped = error.args[1] if len(error.args) > 1 else None
    return str(error.args[0]).partition(": ")[2].startswith("HTTP 401 ") or (
        isinstance(wrapped, aiohttp.ClientResponseError) and wrapped.status == 401
    )


class KodiConnection:
    """A connection to Kodi interface."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str | None,
        password: str | None,
        ssl: bool,
        timeout: float | None,
        session: aiohttp.ClientSession | None,
    ) -> None:
        """Initialize the object."""
        self._kwargs: dict[str, Any] = {"timeout": timeout, "session": session}

        if username is not None:
            if password is None:
                password = ""
            self._kwargs["headers"] = {
                "Authorization": _basic_auth_header(username, password)
            }
            image_auth_string = f"{username}:{password}@"
        else:
            image_auth_string = ""

        http_protocol = "https" if ssl else "http"

        self._image_url = (
            f"{http_protocol}://{image_auth_string}{_url_host(host)}:{port}/image"
        )

    async def connect(self) -> None:
        """Connect to kodi."""
        pass

    async def close(self) -> None:
        """Close the connection."""
        pass

    @property
    def server(self) -> Any:
        raise NotImplementedError

    @property
    def connected(self) -> bool:
        """Is the server connected."""
        raise NotImplementedError

    @property
    def can_subscribe(self) -> bool:
        return False

    def subscribe(
        self, method: str, callback: NotificationCallback
    ) -> Callable[[], None]:
        """Subscribe to a Kodi notification."""
        raise NotImplementedError("This connection does not receive notifications")

    def on_disconnect(self, callback: DisconnectCallback) -> Callable[[], None]:
        """Call a callback when the connection to Kodi is lost.

        Available when can_subscribe is True.
        """
        raise NotImplementedError("This connection does not stay open")

    def thumbnail_url(self, thumbnail: str | None) -> str | None:
        """Get the URL for a thumbnail."""
        if thumbnail is None:
            return None

        url_components = urllib.parse.urlparse(thumbnail)
        if url_components.scheme == "image":
            return f"{self._image_url}/{urllib.parse.quote_plus(thumbnail)}"
        return None


class KodiHTTPConnection(KodiConnection):
    """An HTTP connection to Kodi."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str | None,
        password: str | None,
        ssl: bool,
        timeout: float | None,
        session: aiohttp.ClientSession | None,
    ) -> None:
        """Initialize the object."""
        self._created_session = session is None
        if session is None:
            session = aiohttp.ClientSession()
        self._session: aiohttp.ClientSession | None = session
        super().__init__(host, port, username, password, ssl, timeout, session)

        http_protocol = "https" if ssl else "http"

        http_url = f"{http_protocol}://{_url_host(host)}:{port}/jsonrpc"

        self._http_server = jsonrpc_async.Server(http_url, **self._kwargs)

    @property
    def connected(self) -> bool:
        """Is the server connected."""
        return True

    async def close(self) -> None:
        """Close the connection."""
        self._http_server = None
        if self._created_session and self._session is not None:
            await self._session.close()
            self._session = None
            self._created_session = False

    @property
    def server(self) -> Any:
        """Active server for json-rpc requests."""
        return self._http_server


class KodiWSConnection(KodiConnection):
    """A WS connection to Kodi."""

    def __init__(
        self,
        host: str,
        port: int,
        ws_port: int,
        username: str | None,
        password: str | None,
        ssl: bool,
        timeout: float | None,
        session: aiohttp.ClientSession | None,
    ) -> None:
        """Initialize the object."""
        super().__init__(host, port, username, password, ssl, timeout, session)

        ws_protocol = "wss" if ssl else "ws"
        ws_url = f"{ws_protocol}://{_url_host(host)}:{ws_port}/jsonrpc"

        self._ws_server = jsonrpc_websocket.Server(ws_url, **self._kwargs)
        self._subscriptions: dict[str, list[NotificationCallback]] = {}
        self._ws_task: "asyncio.Task[None]" | None = None
        self._timeout = timeout
        self._disconnect_callbacks: list[DisconnectCallback] = []
        self._disconnect_tasks: set["asyncio.Task[None]"] = set()
        # Incremented by close(), so a lost connection can tell it was closed
        self._close_count = 0
        self._connect_lock: asyncio.Lock | None = None
        # The handshake of the running connect(), so close() can stop it
        self._handshake: "asyncio.Task[Callable[[asyncio.Task[None]], None]]" | None = (
            None
        )

    @property
    def connected(self) -> bool:
        """Return whether websocket is connected."""
        return cast(bool, self._ws_server.connected)

    @property
    def can_subscribe(self) -> bool:
        return True

    def subscribe(
        self, method: str, callback: NotificationCallback
    ) -> Callable[[], None]:
        """Subscribe to a Kodi notification, for example "Player.OnPlay".

        The callback is called with the sender and the data of the
        notification, and it can be a coroutine function. More than one
        callback can subscribe to the same notification. Returns a function
        that removes the subscription.

        Subscriptions stay active across reconnects, so subscribe only once
        per callback. Do not assign a handler on ``server`` for a
        notification that is also subscribed here, because the two would
        replace each other. Notification names with a part starting with an
        underscore cannot be subscribed to.
        """
        callbacks = self._subscriptions.get(method)
        if callbacks is None:
            callbacks = self._subscriptions[method] = []
            *path, name = method.split(".")
            target = self._ws_server
            for part in path:
                target = getattr(target, part)
            setattr(target, name, self._dispatcher(method))
        callbacks.append(callback)

        def unsubscribe() -> None:
            if callback in callbacks:
                callbacks.remove(callback)

        return unsubscribe

    def _dispatcher(self, method: str) -> Callable[..., Any]:
        """Return a handler that calls every callback subscribed to method."""

        async def dispatch(sender: str, data: Any) -> None:
            for callback in list(self._subscriptions[method]):
                try:
                    result = callback(sender, data)
                    if inspect.isawaitable(result):
                        await result
                except Exception:
                    _LOGGER.exception("Error in callback for %s", method)

        return dispatch

    def on_disconnect(self, callback: DisconnectCallback) -> Callable[[], None]:
        """Call a callback when the connection to Kodi is lost.

        The callback gets the exception that ended the connection, for example
        a TransportError for a malformed message, or None otherwise. A network
        drop gives None as well, so None does not mean that Kodi shut down
        cleanly. It is called once the connection has finished closing, and it
        can be a coroutine function. It is not called for a connection closed
        with close(), and callbacks that did not run yet are skipped once
        close() is called, while a callback that is already running is not
        stopped. Callbacks are called one after another, so one that awaits
        delays the next ones. A loss is not reported either if connect() is
        called before the lost connection finished closing. The callback stays
        registered across reconnects, so register it only once. Returns a
        function that removes it.
        """
        self._disconnect_callbacks.append(callback)

        def remove() -> None:
            if callback in self._disconnect_callbacks:
                self._disconnect_callbacks.remove(callback)

        return remove

    async def connect(self) -> None:
        """Connect to kodi over websocket.

        Concurrent calls open a single connection. If close() is called while
        connect() is running and the connection is not open yet, connect()
        raises CannotConnectError and leaves no connection open.
        """
        close_count = self._close_count
        # Created here, so that it belongs to the running event loop
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            if close_count != self._close_count:
                raise CannotConnectError("Closed while connecting")
            if self.connected:
                return
            previous = self._ws_task
            if previous is not None:
                # Abort a read loop that is still closing an earlier connection
                previous.cancel()
            handshake = asyncio.ensure_future(self._ws_connect())
            self._handshake = handshake
            try:
                await asyncio.wait([handshake], timeout=self._timeout)
            except asyncio.CancelledError:
                if not handshake.done():
                    handshake.cancel()
                    await asyncio.wait([handshake])
                if not handshake.cancelled() and handshake.exception() is None:
                    # The connection opened right before the cancellation, so
                    # close it. If its read loop already ended, the loss is
                    # still reported.
                    task = cast("asyncio.Task[None]", self._ws_task)
                    task.remove_done_callback(handshake.result())
                    task.add_done_callback(_ws_loop_done)
                    await self._close_websocket_bounded(task)
                raise
            finally:
                self._handshake = None
            if not handshake.done():
                handshake.cancel()
                await asyncio.wait([handshake])
                if not handshake.cancelled():
                    # Retrieve an error the handshake ended with meanwhile
                    handshake.exception()
                raise CannotConnectError(
                    f"Timed out after {self._timeout} s"
                ) from asyncio.TimeoutError()
            if handshake.cancelled():
                raise CannotConnectError("Closed while connecting")
            try:
                handshake.result()
            except jsonrpc_base.jsonrpc.TransportError as error:
                raise CannotConnectError(str(error)) from error

    async def _ws_connect(self) -> Callable[["asyncio.Task[None]"], None]:
        """Open the websocket and keep its read loop task.

        Returns the callback that reports a lost connection.
        """
        close_count = self._close_count
        task = await self._ws_server.ws_connect()
        # Store the read loop for close(). With an eager task factory it can
        # already run inside ws_connect(), before this line.
        self._ws_task = task
        callback = functools.partial(self._loop_done, close_count)
        task.add_done_callback(callback)
        return callback

    def _loop_done(self, close_count: int, task: "asyncio.Task[None]") -> None:
        """Call the disconnect callbacks if the connection was lost."""
        _ws_loop_done(task)
        if task.cancelled() or not self._disconnect_callbacks:
            return
        dispatch = asyncio.ensure_future(
            self._dispatch_disconnect(task.exception(), close_count)
        )
        # Keep a reference, so the task is not garbage collected while running
        self._disconnect_tasks.add(dispatch)
        dispatch.add_done_callback(self._disconnect_tasks.discard)

    async def _dispatch_disconnect(
        self, error: BaseException | None, close_count: int
    ) -> None:
        """Call every disconnect callback until close() is called."""
        for callback in list(self._disconnect_callbacks):
            if close_count != self._close_count:
                return
            try:
                result = callback(error)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                _LOGGER.exception("Error in disconnect callback")

    async def close(self) -> None:
        """Close the connection.

        Waits at most ``timeout`` seconds for the connection to close, then
        aborts it. With ``timeout=None`` it waits indefinitely. A running
        connect() that has not opened the connection yet is stopped as well.
        """
        self._close_count += 1
        handshake = self._handshake
        # Once connected, the handshake is only finishing (for example when a
        # notification callback calls close()), and the websocket of the new
        # connection is closed below
        if handshake is not None and not self.connected:
            handshake.cancel()
            await asyncio.wait([handshake], timeout=self._timeout)
        await self._close_websocket_bounded(self._ws_task)

    async def _close_websocket_bounded(self, task: asyncio.Task[None] | None) -> None:
        """Close the websocket, and abort it after the timeout."""
        try:
            await asyncio.wait_for(self._close_websocket(task), self._timeout)
        except asyncio.TimeoutError:
            if task is not None:
                task.cancel()
                await asyncio.wait([task])

    async def _close_websocket(self, task: asyncio.Task[None] | None) -> None:
        """Close the websocket and wait for its read loop to end."""
        await self._ws_server.close()
        if task is not None:
            await asyncio.wait([task])

    @property
    def server(self) -> Any:
        """Active server for json-rpc requests."""
        return self._ws_server


def _ws_loop_done(task: "asyncio.Task[None]") -> None:
    """Retrieve the exception that ended a websocket read loop."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        _LOGGER.debug("Websocket connection to Kodi lost", exc_info=error)


class Kodi:
    """A high level Kodi interface."""

    def __init__(self, connection: KodiConnection) -> None:
        """Initialize the object."""
        self._conn = connection
        self._server = connection.server

    async def ping(self) -> bool:
        """Ping the server."""
        try:
            response = await self._server.JSONRPC.Ping()
            return cast(bool, response == "pong")
        except jsonrpc_base.jsonrpc.TransportError as error:
            if is_unauthorized(error):
                raise InvalidAuthError from error
            else:
                raise CannotConnectError(str(error)) from error

    async def get_application_properties(self, properties: list[str]) -> dict[str, Any]:
        """Get value of given properties."""
        return cast(
            dict[str, Any], await self._server.Application.GetProperties(properties)
        )

    async def get_player_properties(
        self, player: dict[str, Any], properties: list[str]
    ) -> dict[str, Any]:
        """Get value of given properties."""
        return cast(
            dict[str, Any],
            await self._server.Player.GetProperties(player["playerid"], properties),
        )

    async def get_playing_item_properties(
        self, player: dict[str, Any], properties: list[str]
    ) -> dict[str, Any]:
        """Get value of given properties."""
        return cast(
            dict[str, Any],
            (await self._server.Player.GetItem(player["playerid"], properties))["item"],
        )

    async def get_stream_info(self, player: dict[str, Any]) -> dict[str, Any]:
        """Get the video and audio streams, HDR and display details.

        Returns the stream properties of the player, the raw HDR, resolution
        and display info labels under "infolabels" and the HDR formats named
        in the file name or its folder name under "hdrhints". Info labels
        unknown to the Kodi version are returned as empty strings. Embedded
        cover art is left out of "videostreams" unless it is the current
        video stream.
        """
        info, labels = await asyncio.gather(
            self.get_player_properties(player, _STREAM_INFO_PROPERTIES),
            self._server.XBMC.GetInfoLabels(_STREAM_INFO_LABELS),
        )
        # Kodi answers null once its GUI messenger stopped while shutting down
        labels = labels or dict.fromkeys(_STREAM_INFO_LABELS, "")
        current = info.get("currentvideostream") or {}
        info["videostreams"] = [
            stream
            for stream in info.get("videostreams") or []
            if stream.get("codec") not in _COVER_ART_CODECS
            or stream.get("index") == current.get("index")
        ]
        info["infolabels"] = labels
        info["hdrhints"] = _hdr_hints(
            labels.get("Player.Filename"), labels.get("Player.Folderpath")
        )
        return cast(dict[str, Any], info)

    async def get_infobooleans(self, booleans: list[str]) -> dict[str, bool]:
        """Get the values of the given info booleans, keyed by the names asked."""
        return cast(
            dict[str, bool],
            await self._server.XBMC.GetInfoBooleans(booleans=booleans) or {},
        )

    async def volume_up(self) -> None:
        """Send volume up command."""
        await self._server.Input.ExecuteAction("volumeup")

    async def volume_down(self) -> None:
        """Send volume down command."""
        await self._server.Input.ExecuteAction("volumedown")

    async def set_volume_level(self, volume: int | str) -> None:
        """Set volume level, range 0-100."""
        await self._server.Application.SetVolume(volume)

    async def mute(self, mute: bool | str) -> None:
        """Send (un)mute command."""
        await self._server.Application.SetMute(mute)

    async def _set_play_state(self, state: bool | str) -> bool:
        players = await self.get_players()
        if not players:
            return False
        await self._server.Player.PlayPause(players[0]["playerid"], state)
        return True

    async def play_pause(self) -> bool:
        """Send toggle command.

        Return False if no player is active.
        """
        return await self._set_play_state("toggle")

    async def play(self) -> bool:
        """Send play command.

        Return False if no player is active.
        """
        return await self._set_play_state(True)

    async def pause(self) -> bool:
        """Send pause command.

        Return False if no player is active.
        """
        return await self._set_play_state(False)

    async def stop(self) -> bool:
        """Send stop command.

        Return False if no player is active.
        """
        players = await self.get_players()
        if not players:
            return False
        await self._server.Player.Stop(players[0]["playerid"])
        return True

    async def _goto(self, direction: str) -> bool:
        players = await self.get_players()
        if not players:
            return False

        player_id = players[0]["playerid"]
        if direction == "previous":
            # Kodi goes to the start of a seekable item that played past a
            # threshold, seek to it first so that previous changes the item.
            seekable = await self._server.Player.GetProperties(player_id, ["canseek"])
            if seekable.get("canseek"):
                await self._server.Player.Seek(player_id, {"percentage": 0})

        await self._server.Player.GoTo(player_id, direction)
        return True

    async def next_track(self) -> bool:
        """Send next track command.

        Return False if no player is active.
        """
        return await self._goto("next")

    async def previous_track(self) -> bool:
        """Send previous track command.

        Return False if no player is active.
        """
        return await self._goto("previous")

    async def media_seek(self, position: float) -> bool:
        """Send seek command.

        Return False if no player is active. Raise ValueError for a negative
        or not finite position.
        """
        players = await self.get_players()
        if not players:
            return False
        if not math.isfinite(position * 1000) or position < 0:
            raise ValueError(f"Invalid position: {position}")

        seconds, milliseconds = divmod(round(position * 1000), 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        time = {
            "hours": hours,
            "minutes": minutes,
            "seconds": seconds,
            "milliseconds": milliseconds,
        }

        await self._server.Player.Seek(players[0]["playerid"], {"time": time})
        return True

    async def play_item(self, item: dict[str, Any]) -> None:
        await self._server.Player.Open(**{"item": item})

    async def play_channel(self, channel_id: int) -> None:
        """Play the given channel."""
        await self.play_item({"channelid": channel_id})

    async def play_playlist(self, playlist_id: int) -> None:
        """Play the given playlist."""
        await self.play_item({"playlistid": playlist_id})

    async def play_directory(self, directory: str) -> None:
        """Play the given directory."""
        await self.play_item({"directory": directory})

    async def play_file(self, file: str) -> None:
        """Play the given file."""
        await self.play_item({"file": file})

    async def set_shuffle(self, shuffle: bool | str) -> bool:
        """Set shuffle mode, for the first player.

        Return False if no player is active.
        """
        players = await self.get_players()
        if not players:
            return False
        await self._server.Player.SetShuffle(
            **{"playerid": players[0]["playerid"], "shuffle": shuffle}
        )
        return True

    async def call_method(self, method: str, /, **kwargs: Any) -> Any:
        """Run Kodi JSONRPC API method with params."""
        if "." not in method or len(method.split(".")) != 2:
            raise ValueError(f"Invalid method: {method}")
        return await getattr(self._server, method)(**kwargs)

    async def add_to_playlist(
        self, playlist_id: int, item: dict[str, Any] | list[dict[str, Any]]
    ) -> None:
        """Add to a playlist, item is one Playlist.Item or a list of them."""
        await self._server.Playlist.Add(**{"playlistid": playlist_id, "item": item})

    async def _add_item_to_playlist(self, item: dict[str, Any]) -> None:
        await self.add_to_playlist(0, item)

    async def add_song_to_playlist(self, song_id: int) -> None:
        """Add song to default playlist (i.e. playlistid=0)."""
        await self._add_item_to_playlist({"songid": song_id})

    async def add_album_to_playlist(self, album_id: int) -> None:
        """Add album to default playlist (i.e. playlistid=0)."""
        await self._add_item_to_playlist({"albumid": album_id})

    async def add_artist_to_playlist(self, artist_id: int) -> None:
        """Add album to default playlist (i.e. playlistid=0)."""
        await self._add_item_to_playlist({"artistid": artist_id})

    async def clear_playlist(self, playlist_id: int = 0) -> None:
        """Clear a playlist, by default the music playlist (0)."""
        await self._server.Playlist.Clear(**{"playlistid": playlist_id})

    async def get_artists(
        self,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get artists list."""
        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetArtists(
                **_build_query(properties=properties, filter=filter, limits=limits)
            ),
        )

    async def get_artist_details(
        self, artist_id: int | None = None, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get artist details."""
        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetArtistDetails(
                **_build_query(artistid=artist_id, properties=properties)
            ),
        )

    async def get_albums(
        self,
        artist_id: int | None = None,
        album_id: int | None = None,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get albums list.

        Kodi has no album ID filter for albums, get_album_details() gets one
        album. Kodi takes one filter, so a non-empty filter cannot be combined
        with artist_id.
        """
        if album_id:
            raise ValueError("Albums cannot be listed by album_id")
        id_filter: dict[str, int] = {}
        if artist_id:
            id_filter["artistid"] = artist_id
        if filter and id_filter:
            raise ValueError("filter cannot be combined with artist_id")

        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetAlbums(
                **_build_query(
                    filter=filter or id_filter, properties=properties, limits=limits
                )
            ),
        )

    async def get_album_details(
        self, album_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get album details."""
        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetAlbumDetails(
                **_build_query(albumid=album_id, properties=properties)
            ),
        )

    async def get_songs(
        self,
        artist_id: int | None = None,
        album_id: int | None = None,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get songs list.

        Kodi takes one filter, so only one of artist_id, album_id and a
        non-empty filter can be given.
        """
        id_filter: dict[str, int] = {}
        if artist_id:
            id_filter["artistid"] = artist_id
        if album_id:
            id_filter["albumid"] = album_id
        if len(id_filter) + bool(filter) > 1:
            raise ValueError("artist_id, album_id and filter cannot be combined")

        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetSongs(
                **_build_query(
                    filter=filter or id_filter, properties=properties, limits=limits
                )
            ),
        )

    async def get_song_details(
        self, song_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self._server.AudioLibrary.GetSongDetails(
                **_build_query(songid=song_id, properties=properties)
            ),
        )

    async def get_movies(
        self,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get movies list."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetMovies(
                **_build_query(properties=properties, filter=filter, limits=limits)
            ),
        )

    async def get_movie_details(
        self, movie_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get movie details."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetMovieDetails(
                **_build_query(movieid=movie_id, properties=properties)
            ),
        )

    async def get_seasons(
        self, tv_show_id: int | None, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get seasons list."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetSeasons(
                **_build_query(tvshowid=tv_show_id, properties=properties)
            ),
        )

    async def get_season_details(
        self, season_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get songs list."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetSeasonDetails(
                **_build_query(seasonid=season_id, properties=properties)
            ),
        )

    async def get_episodes(
        self,
        tv_show_id: int | None,
        season_id: int | None,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get episodes list.

        Without tv_show_id Kodi rejects a season above 0 and the genre,
        genreid and actor filters.
        """
        params = _build_query(
            tvshowid=tv_show_id,
            season=season_id,
            properties=properties,
            filter=filter,
            limits=limits,
        )
        if type(season_id) is int and season_id == 0:
            params["season"] = 0

        return cast(
            dict[str, Any], await self._server.VideoLibrary.GetEpisodes(**params)
        )

    async def get_episode_details(
        self, episode_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetEpisodeDetails(
                **_build_query(episodeid=episode_id, properties=properties)
            ),
        )

    async def get_tv_shows(
        self,
        properties: list[str] | None = None,
        *,
        filter: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Get tv shows list."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetTVShows(
                **_build_query(properties=properties, filter=filter, limits=limits)
            ),
        )

    async def get_tv_show_details(
        self, tv_show_id: int | None = None, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get songs list."""
        return cast(
            dict[str, Any],
            await self._server.VideoLibrary.GetTVShowDetails(
                **_build_query(tvshowid=tv_show_id, properties=properties)
            ),
        )

    async def get_channels(
        self, channel_group_id: int | str, properties: list[str] | None = None
    ) -> dict[str, Any]:
        """Get channels list."""
        return cast(
            dict[str, Any],
            await self._server.PVR.GetChannels(
                **_build_query(channelgroupid=channel_group_id, properties=properties)
            ),
        )

    async def get_channel_details(
        self, channel_id: int, properties: list[str] | None = None
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self._server.PVR.GetChannelDetails(
                **_build_query(channelid=channel_id, properties=properties)
            ),
        )

    async def get_players(self) -> list[dict[str, Any]]:
        """Return the active player objects."""
        return cast(list[dict[str, Any]], await self._server.Player.GetActivePlayers())

    async def send_notification(
        self,
        title: str,
        message: str,
        icon: str = "info",
        displaytime: int = 10000,
    ) -> None:
        """Display on-screen message."""
        await self._server.GUI.ShowNotification(title, message, icon, displaytime)

    def thumbnail_url(self, thumbnail: str | None) -> str | None:
        """Get the URL for a thumbnail."""
        return self._conn.thumbnail_url(thumbnail)


def _build_query(**kwargs: Any) -> dict[str, Any]:
    """Build query."""
    return {key: val for key, val in kwargs.items() if val}


class CannotConnectError(Exception):
    """Exception to indicate an error in connection."""


class InvalidAuthError(Exception):
    """Exception to indicate an error in authentication."""
