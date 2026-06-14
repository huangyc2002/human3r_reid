#!/bin/bash
set -euo pipefail

urle () { [[ "${1}" ]] || return 1; local LANG=C i x; for (( i = 0; i < ${#1}; i++ )); do x="${1:i:1}"; [[ "${x}" == [a-zA-Z0-9.~-] ]] && echo -n "${x}" || printf '%%%02X' "'${x}"; done; echo; }

check_zip_file () {
    local zip_path="$1"
    local model_name="$2"
    if ! unzip -tq "$zip_path" >/dev/null 2>&1; then
        echo ""
        echo "[ERROR] Failed to download a valid ${model_name} archive: ${zip_path}"
        echo "Likely causes:"
        echo "1) username/password is wrong;"
        echo "2) you have not accepted the license terms on the model website."
        echo ""
        echo "Please login manually first and accept terms:"
        echo "- SMPL-X: https://smpl-x.is.tue.mpg.de"
        echo "- SMPL:   https://smpl.is.tue.mpg.de"
        exit 1
    fi
}

ensure_gdown () {
    if command -v gdown >/dev/null 2>&1; then
        echo "gdown found: $(command -v gdown)"
        return 0
    fi
    if python -m gdown --help >/dev/null 2>&1; then
        echo "gdown python module found; will use: python -m gdown"
        return 0
    fi

    echo ""
    echo "[ERROR] gdown is not installed."
    echo "Install it in your current environment, then rerun:"
    echo "  pip install gdown"
    exit 1
}

# # SMPL-X model
echo -e "\nYou need to register at https://smpl-x.is.tue.mpg.de"
read -p "Username (SMPL-X):" username
read -s -p "Password (SMPL-X):" password
echo ""
username=$(urle $username)
password=$(urle $password)

mkdir -p src/models
wget --post-data "username=$username&password=$password" 'https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=models_smplx_v1_1.zip' -O './src/models/smplx.zip' --no-check-certificate --continue
check_zip_file './src/models/smplx.zip' "SMPL-X"
unzip src/models/smplx.zip -d src/models/smplx
mv src/models/smplx/models/smplx/* src/models/smplx/
rm -rf src/models/smplx/models
rm -rf src/models/smplx.zip


# SMPL Male and Female model
echo -e "\nYou need to register at https://smpl.is.tue.mpg.de"
read -p "Username (SMPL):" username
read -s -p "Password (SMPL):" password
echo ""
username=$(urle $username)
password=$(urle $password)

mkdir -p src/models/smpl
wget --post-data "username=$username&password=$password" 'https://download.is.tue.mpg.de/download.php?domain=smpl&sfile=SMPL_python_v.1.1.0.zip' -O './src/models/smpl/smpl.zip' --no-check-certificate --continue
check_zip_file './src/models/smpl/smpl.zip' "SMPL"
unzip src/models/smpl/smpl.zip -d src/models/smpl/smpl
mv src/models/smpl/smpl/SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl src/models/smpl/SMPL_NEUTRAL.pkl
mv src/models/smpl/smpl/SMPL_python_v.1.1.0/smpl/models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl src/models/smpl/SMPL_FEMALE.pkl
mv src/models/smpl/smpl/SMPL_python_v.1.1.0/smpl/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl src/models/smpl/SMPL_MALE.pkl
rm -rf src/models/smpl/smpl
rm -rf src/models/smpl/smpl.zip

# Supplementary SMPL and SMPL-X files
ensure_gdown
if command -v gdown >/dev/null 2>&1; then
    gdown --folder -O ./src/models/ https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link
else
    python -m gdown --folder -O ./src/models/ https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link
fi
mv src/models/J_regressor_h36m.npy src/models/smpl/J_regressor_h36m.npy
mv src/models/smplx2smpl.pkl src/models/smplx/smplx2smpl.pkl
