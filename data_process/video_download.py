from __future__ import annotations

from pathlib import Path
from typing import Optional
from urllib.parse import urlparse


def download_video(
    url: str,
    output_dir: str = "./download",
    filename_template: str = "%(title).120s_%(id)s.%(ext)s",
    max_height: Optional[int] = 1080,
    retries: int = 10,
    write_info_json: bool = True,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    cookiefile: Optional[str] = None,
    cookies_from_browser: Optional[str] = None,
    proxy: Optional[str] = None,
) -> str:
    """
    Download a single video with yt-dlp and return the final file path.

    Args:
        url: Video URL.
        output_dir: Directory where files are saved.
        filename_template: yt-dlp output template.
        max_height: Max video height. Use None for best available.
        retries: Retry count for network/download failures.
        write_info_json: Whether to save metadata json.
        start_sec: Optional start time (seconds) for clip extraction.
        end_sec: Optional end time (seconds) for clip extraction.
        cookiefile: Optional Netscape-format cookies txt for sites requiring login.
        cookies_from_browser: Optional browser name for yt-dlp cookie import.
            Examples: "chrome", "firefox", "edge", "safari".
        proxy: Optional proxy URL. Use empty string "" to disable proxy env vars.

    Returns:
        Absolute path of the downloaded media file.
    """
    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError as exc:
        raise ImportError(
            "yt-dlp is not installed. Run: pip install -U yt-dlp"
        ) from exc

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if max_height is None:
        fmt = "bv*+ba/b"
    else:
        fmt = f"bv*[height<={max_height}]+ba/b[height<={max_height}]"

    ydl_opts = {
        "format": fmt,
        "outtmpl": str(out_dir / filename_template),
        "retries": retries,
        "fragment_retries": retries,
        "concurrent_fragment_downloads": 8,
        "noplaylist": True,
        "merge_output_format": "mp4",
        "writeinfojson": write_info_json,
    }
    if cookiefile:
        cookie_path = Path(cookiefile).expanduser().resolve()
        if not cookie_path.exists():
            raise FileNotFoundError(f"cookiefile not found: {cookie_path}")
        ydl_opts["cookiefile"] = str(cookie_path)
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)
    if proxy is not None:
        ydl_opts["proxy"] = proxy
    if start_sec is not None and start_sec < 0:
        raise ValueError("start_sec must be >= 0")
    if end_sec is not None and end_sec < 0:
        raise ValueError("end_sec must be >= 0")
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise ValueError("end_sec must be greater than start_sec")
    if start_sec is not None or end_sec is not None:
        start = 0.0 if start_sec is None else float(start_sec)
        end = float("inf") if end_sec is None else float(end_sec)
        ydl_opts["download_ranges"] = download_range_func(None, [(start, end)])
        ydl_opts["force_keyframes_at_cuts"] = True

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None:
                raise RuntimeError(f"Failed to download: {url}")
            final_path = ydl.prepare_filename(info)
            requested = info.get("requested_downloads") or []
            if requested and requested[0].get("filepath"):
                final_path = requested[0]["filepath"]
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc)
        domain = (urlparse(url).hostname or "").lower()
        proxy_blocked = "unable to connect to proxy" in msg.lower()
        browser_cookie_not_found = "could not find" in msg.lower() and "cookies database" in msg.lower()
        youku_login_blocked = "youku" in domain and (
            "error -3007" in msg.lower() or "请先登录" in msg
        )
        if browser_cookie_not_found:
            raise RuntimeError(
                "Failed to load browser cookies on this machine.\n"
                "The selected browser profile/cookie database was not found.\n"
                "Use one of these options:\n"
                "1) Pass cookiefile='/path/to/cookies.txt' exported on your desktop browser.\n"
                "2) Set cookies_from_browser to a browser that exists on this machine.\n"
                "3) Clear YTDLP_COOKIES_FROM_BROWSER if this machine has no GUI browser."
            ) from exc
        if proxy_blocked:
            raise RuntimeError(
                "Network proxy connection failed while downloading video.\n"
                "If you do not need a proxy, disable it by passing proxy=''\n"
                "or clearing HTTP_PROXY/HTTPS_PROXY/ALL_PROXY environment variables.\n"
                "If you do need one, pass a valid proxy URL via proxy='http://host:port'."
            ) from exc
        if youku_login_blocked:
            raise RuntimeError(
                "Youku requires a logged-in session for this video (error -3007).\n"
                "Provide cookies via one of these options:\n"
                "1) cookiefile='/path/to/cookies.txt'\n"
                "2) cookies_from_browser='chrome' (or firefox/edge/safari)"
            ) from exc
        raise RuntimeError(f"Video download failed for {url}: {msg}") from exc

    return str(Path(final_path).resolve())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download one video via yt-dlp.")
    parser.add_argument("url", type=str, help="Video URL")
    parser.add_argument("--output_dir", type=str, default="./downloads")
    parser.add_argument("--max_height", type=int, default=1080)
    parser.add_argument("--no_info_json", action="store_true")
    parser.add_argument("--start_sec", type=float, default=None)
    parser.add_argument("--end_sec", type=float, default=None)
    parser.add_argument("--cookiefile", type=str, default=None)
    parser.add_argument("--cookies_from_browser", type=str, default=None)
    parser.add_argument("--proxy", type=str, default=None)
    args = parser.parse_args()

    saved = download_video(
        url=args.url,
        output_dir=args.output_dir,
        max_height=args.max_height,
        write_info_json=not args.no_info_json,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        cookiefile=args.cookiefile,
        cookies_from_browser=args.cookies_from_browser,
        proxy=args.proxy,
    )
    print(saved)
