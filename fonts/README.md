# Project CJK Book Font Pool (`fonts/`)

Place any additional static `.ttf`, `.otf`, or `.ttc` Chinese book fonts in this directory.
`bookrecon.glyphs.retrieve.discover_cjk_fonts()` scans this directory first (ahead of user, TeX Live, and macOS system font directories) during both S4 body font retrieval and Stage-A per-level hierarchy font inversion.
