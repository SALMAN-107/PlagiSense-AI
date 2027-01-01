"""Bounded, permission-aware retrieval of public HTML/text source pages."""
from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser
from typing import Any

_MAX_BYTES = 2 * 1024 * 1024
_TIMEOUT = 12
_USER_AGENT = "PlagiSenseAI/2.0 (+public-source-check)"


class SourceFetchError(RuntimeError):
    """Raised when a public source cannot safely be retrieved."""


class _TextExtractor(HTMLParser):
    """Extract readable HTML text while ignoring non-content elements."""
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP:
            self.skip_depth += 1
        elif tag.lower() in {"p", "div", "article", "section", "li", "h1", "h2", "h3", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag.lower() in {"p", "div", "article", "section", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth and data.strip():
            self.parts.append(data.strip())


def _validate_public_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SourceFetchError("Only public HTTP/HTTPS URLs are supported.")
    if parsed.username or parsed.password:
        raise SourceFetchError("URLs containing embedded credentials are not allowed.")
    host = parsed.hostname.rstrip(".").casefold()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise SourceFetchError("Local network hosts are not allowed.")
    try:
        addresses = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        raise SourceFetchError(f"Could not resolve source host: {exc}") from exc
    if not addresses:
        raise SourceFetchError("Source host did not resolve to an address.")
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0].split("%")[0])
        if not ip.is_global:
            raise SourceFetchError("Private, local, or reserved network addresses are not allowed.")
    return parsed


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> None:
        return None


def _robots_allowed(url: str, user_agent: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    robots_url = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/robots.txt", "", "", ""))
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)
    try:
        request = urllib.request.Request(robots_url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read(256 * 1024).decode("utf-8", errors="replace")
        parser.parse(body.splitlines())
        return parser.can_fetch(user_agent, url)
    except Exception:
        # Fail closed when robots.txt cannot be checked.
        return False


def fetch_public_page(url: str, *, max_bytes: int = _MAX_BYTES,
                      check_robots: bool = True) -> dict[str, Any]:
    """Fetch a public HTML/text page with size/time limits and robots.txt check."""
    current = url
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(4):
        parsed = _validate_public_url(current)
        if check_robots and not _robots_allowed(current, _USER_AGENT):
            raise SourceFetchError("Page retrieval disallowed or robots.txt could not be checked.")
        request = urllib.request.Request(
            current, headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain;q=0.9"}
        )
        try:
            response = opener.open(request, timeout=_TIMEOUT)
        except urllib.error.HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308}:
                location = exc.headers.get("Location")
                if not location:
                    raise SourceFetchError("Source returned a redirect without a destination.")
                current = urllib.parse.urljoin(current, location)
                continue
            raise SourceFetchError(f"Source returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SourceFetchError(f"Could not retrieve source page: {exc}") from exc

        with response:
            content_type = response.headers.get_content_type().lower()
            if content_type not in {"text/html", "text/plain"}:
                raise SourceFetchError(f"Unsupported source content type: {content_type}.")
            payload = response.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise SourceFetchError("Source page exceeds the 2 MB retrieval limit.")
            charset = response.headers.get_content_charset() or "utf-8"
            raw = payload.decode(charset, errors="replace")
        if content_type == "text/html":
            parser = _TextExtractor()
            parser.feed(raw)
            text = " ".join(" ".join(parser.parts).split())
        else:
            text = " ".join(raw.split())
        if len(text) < 100:
            raise SourceFetchError("Source page did not contain enough readable text.")
        return {"url": current, "content_type": content_type, "text": text,
                "characters": len(text), "retrieval_status": "full_text_retrieved"}
    raise SourceFetchError("Too many redirects while retrieving source.")
