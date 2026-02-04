from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
    )

    supabase_url: str
    supabase_key: str
    anthropic_api_key: str = ""
    download_dir: str = "./data/pdfs"
    crawl_delay: float = 2.0
    max_retries: int = 3
    log_level: str = "INFO"

    # DOJ base URL and sections
    doj_base: str = "https://www.justice.gov"
    crawl_sections: list[str] = [
        "/epstein/court-records",
        "/epstein/doj-disclosures",
        "/epstein/foia",
    ]

    max_download_size: int = 500 * 1024 * 1024  # 500 MB

    user_agent: str = (
        "EpsteinScraper/0.1 (academic research; "
        "https://github.com/example/epstein-scraper)"
    )


settings = Settings()
