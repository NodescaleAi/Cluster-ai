TERMUX_PKG_HOMEPAGE=https://github.com/NodescaleAi/Cluster-ai
TERMUX_PKG_DESCRIPTION="Native Cluster AI command-line runtime"
TERMUX_PKG_LICENSE="MIT"
TERMUX_PKG_MAINTAINER="NodescaleAi"
TERMUX_PKG_VERSION=0.1.0
TERMUX_PKG_SRCURL=https://github.com/NodescaleAi/Cluster-ai/archive/refs/heads/main.tar.gz
TERMUX_PKG_SHA256=SKIP
TERMUX_PKG_BUILD_IN_SRC=true

termux_step_make_install() {
    install -d "$TERMUX_PREFIX/share/clusterai" "$TERMUX_PREFIX/bin"
    cp -R cluster_ai chat.py generate.py inspect_checkpoint.py termux_doctor.py "$TERMUX_PREFIX/share/clusterai/"
    install -Dm644 requirements.txt "$TERMUX_PREFIX/share/clusterai/requirements.txt"
    install -Dm755 packaging/termux/bin/clusterai "$TERMUX_PREFIX/bin/clusterai"
}
