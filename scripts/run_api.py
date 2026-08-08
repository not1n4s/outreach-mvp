from __future__ import annotations

import uvicorn

from outreach_mvp.config import load_config
from outreach_mvp.logging_config import configure_logging


def main() -> None:
    settings = load_config()
    configure_logging(settings.log_level)
    uvicorn.run(
        "outreach_mvp.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
