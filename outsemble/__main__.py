"""Allow ``python -m outsemble`` to behave like the ``outsemble`` console script."""
from .cli import main

raise SystemExit(main())
