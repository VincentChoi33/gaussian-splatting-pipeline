#!/usr/bin/env bash
# Fetch only the reviewed source revisions. Model files are not build inputs.
set -euo pipefail
dest=${1:?Pass a new source directory}
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Refusing to replace an existing source directory: $dest" >&2
    exit 2
fi
mkdir -p "$dest"
cd "$dest"
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1

checkout() {
    local folder=$1 repo=$2 revision=$3
    shift 3
    git init --quiet "$folder"
    git -C "$folder" remote add origin "https://github.com/$repo.git"
    git -C "$folder" config remote.origin.promisor true
    git -C "$folder" config remote.origin.partialclonefilter blob:none
    git -C "$folder" fetch --quiet --no-tags --depth=1 --filter=blob:none origin "$revision"
    git -C "$folder" sparse-checkout set --no-cone "$@"
    git -C "$folder" checkout --quiet --detach FETCH_HEAD
    test "$(git -C "$folder" rev-parse HEAD)" = "$revision"
    printf '%s %s\n' "$revision" "$folder" >> sources.txt
}

checkout lightning yzslab/gaussian-splatting-lightning ebc2e44886725a5270ff931fd029de6d541ce694 \
    '/main.py' '/internal/' '/configs/' '/requirements/' '/LICENSE*' '/README.md' '/utils/' '!*.ipynb'
checkout hloc cvg/Hierarchical-Localization c13273bd0ecc2917a35910fd843712a1c6243193 \
    '/hloc/' '/setup.py' '/README.md' '/requirements.txt' '/LICENSE*'
checkout lightglue cvg/LightGlue 5a650c444718caffc2669dc0094cde908f42dd73 \
    '/lightglue/' '/pyproject.toml' '/README.md' '/requirements.txt' '/LICENSE*'
checkout gsplat yzslab/gsplat bece115464076aa2f44123e426161a79818d32e2 \
    '/gsplat/' '/setup.py' '/MANIFEST.in' '/README.md' '/LICENSE*' '!.gitmodules'
checkout knn yzslab/simple-knn 44f764299fa305faf6ec5ebd99939e0508331503 '/*'
checkout raster graphdeco-inria/diff-gaussian-rasterization 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d \
    '/setup.py' '/cuda_rasterizer/' '/diff_gaussian_rasterization/' '/*.h' '/*.cpp' '/*.cu' '/LICENSE*'

# Use the gitlinks from the parents instead of following mutable submodule branches.
gitlink() {
    local project=$1 child=$2 repo=$3
    shift 3
    local revision
    revision=$(git -C "$project" rev-parse "HEAD:$child")
    test "$(git -C "$project" ls-tree HEAD "$child" | cut -d' ' -f1)" = 160000
    checkout "$project/$child" "$repo" "$revision" "$@"
}
gitlink gsplat gsplat/cuda/csrc/third_party/glm g-truc/glm '/glm/' '/copying.txt'
gitlink raster third_party/glm g-truc/glm '/glm/' '/copying.txt'
gitlink hloc third_party/SuperGluePretrainedNetwork magicleap/SuperGluePretrainedNetwork \
    '/models/*.py' '/LICENSE*' '/README.md'
test -f hloc/third_party/SuperGluePretrainedNetwork/models/superpoint.py
test -f gsplat/gsplat/cuda/csrc/third_party/glm/glm/glm.hpp
test -f raster/third_party/glm/glm/glm.hpp
test -f gsplat/gsplat/v0_interfaces.py
cat sources.txt
