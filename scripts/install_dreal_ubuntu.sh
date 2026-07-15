#!/usr/bin/env bash
# Install dReal4 and its Python binding on officially supported Ubuntu hosts.
# This script is intentionally conservative: it refuses to apply a 22.04
# installer to an unsupported distribution and can safely be run repeatedly.
set -euo pipefail

readonly PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly VENV="${PROJECT_ROOT}/.venv-dreal"
readonly LOG_DIR="${PROJECT_ROOT}/results/dreal"
readonly LOG_FILE="${LOG_DIR}/install_dreal.log"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

diagnose_failure() {
  status=$?
  echo "ERROR: dReal installation failed (status ${status}). Diagnostic snapshot:"
  python3 --version 2>&1 || true
  echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH-}"
  find /opt/dreal /opt/libibex -maxdepth 4 -type f \
    \( -name dreal -o -name 'libdreal*' -o -name 'libibex*' \) -print 2>/dev/null || true
  if [[ -x "${VENV}/bin/python" ]]; then
    "${VENV}/bin/python" -c "import dreal; print(dreal)" 2>&1 || true
    binding="$(find "${VENV}" -type f -name '_dreal_py*.so' -print -quit 2>/dev/null || true)"
    if [[ -n "${binding}" ]]; then ldd "${binding}" 2>&1 || true; fi
  fi
  exit "${status}"
}
trap diagnose_failure ERR

if ! command -v lsb_release >/dev/null 2>&1; then
  echo "ERROR: lsb_release is required. Install package 'lsb-release'." >&2
  exit 2
fi

ubuntu_version="$(lsb_release -rs)"
case "${ubuntu_version}" in
  22.04|20.04) ;;
  *)
    echo "ERROR: dReal4 publishes install scripts for Ubuntu 20.04/22.04, not ${ubuntu_version}." >&2
    echo "Use an Ubuntu 22.04 host/container or the official dreal/dreal4 Docker image." >&2
    exit 3
    ;;
esac

echo "Ubuntu ${ubuntu_version}; project ${PROJECT_ROOT}"
sudo apt-get update
sudo apt-get install -y curl python3 python3-pip python3-venv

if ! find /opt/dreal -maxdepth 3 -type f -name dreal -print -quit 2>/dev/null | grep -q .; then
  installer_url="https://raw.githubusercontent.com/dreal/dreal4/master/setup/ubuntu/${ubuntu_version}/install.sh"
  echo "Installing the official dReal package from ${installer_url}"
  curl -fsSL "${installer_url}" | sudo bash
else
  echo "Existing /opt/dreal installation found; system install skipped."
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  python3 -m venv "${VENV}"
fi
"${VENV}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV}/bin/python" -m pip install dreal

"${VENV}/bin/python" -c "from dreal import *; print('DREAL_IMPORT_OK')"
"${VENV}/bin/python" "${PROJECT_ROOT}/scripts/check_dreal.py"
echo "dReal installation and SAT/UNSAT smoke tests completed."
