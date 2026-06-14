import os
from pathlib import Path

try:
    from data_process.video_download import download_video
except ModuleNotFoundError:
    from video_download import download_video


DEFAULT_COOKIEFILE = Path(__file__).resolve().parents[1] / "www.bilibili.com_cookies.txt"
DEFAULT_YTDLP_PROXY = "http://127.0.0.1:7890"
cookiefile = os.getenv("YTDLP_COOKIEFILE")
if not cookiefile and DEFAULT_COOKIEFILE.exists():
    cookiefile = str(DEFAULT_COOKIEFILE)
cookies_from_browser = None if cookiefile else os.getenv("YTDLP_COOKIES_FROM_BROWSER")
proxy = os.environ.get("YTDLP_PROXY", DEFAULT_YTDLP_PROXY)

print(f"Using cookiefile: {cookiefile or '<none>'}")
print(f"Using cookies_from_browser: {cookies_from_browser or '<none>'}")
print(f"Using proxy: {proxy or '<none>'}")

urls = [
    "https://www.bilibili.com/video/BV1kJ411n7JD?t=9.3",
    "https://www.bilibili.com/video/BV1Sp421d7rJ?t=669.4",
    ""
    ]

for i, url in enumerate(urls, start=4):
    try:
        path = download_video(
            url,
            output_dir=f"/data/dataset/huangyuchen/movies/{i:04d}",
            filename_template=f"movie_{i:04d}.%(ext)s",
            cookiefile=cookiefile,
            cookies_from_browser=cookies_from_browser,
            proxy=proxy,
        )
        print(path)
    except RuntimeError as exc:
        print(f"Skip failed video {i:04d}: {url}\n{exc}")
