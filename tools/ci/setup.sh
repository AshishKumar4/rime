#!/bin/sh
# As root, once per environment (.armada.json): uv, at the version its installs are locked with.
set -eu
uv_least=0.14.0
curl -LsSf "https://astral.sh/uv/$uv_least/install.sh" | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
