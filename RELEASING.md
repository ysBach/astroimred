# Releasing astroimred

Follow the shared guide: [https://github.com/ysBach/reducers/blob/main/RELEASING.md](https://github.com/ysBach/reducers/blob/main/RELEASING.md).

- Pure Python with `uv_build`: one `py3-none-any` wheel and an sdist. PyPI only, no crates.io.
- Publishing jobs run only in `ysBach/astroimred`. A repository rename needs a
  new guard in `release.yml` and new PyPI publisher settings.
- Older clones may point to the old `fitsmgmt` remote. Check `git remote -v`.
- Installs use the `full` extra.
