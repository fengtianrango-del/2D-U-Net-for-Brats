# Ubuntu 22.04 + Python 3.13 + PyTorch 2.6 CUDA 12.4
FROM ubuntu:22.04

# 避免交互式安装提示
ENV DEBIAN_FRONTEND=noninteractive

# 安装系统依赖 + Python 3.13（手动加 deadsnakes key，绕过 add-apt-repository 的 gpg bug）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gnupg \
    curl \
    gcc \
    g++ \
    && apt-key adv --keyserver keyserver.ubuntu.com --recv-keys F23C5A6CF475977595C89F51BA6932366A755776 \
    && echo "deb http://ppa.launchpad.net/deadsnakes/ppa/ubuntu jammy main" > /etc/apt/sources.list.d/deadsnakes.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.13 \
    python3.13-dev \
    python3.13-venv \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.13 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.13 1

# 安装 pip
RUN python3.13 -m ensurepip --upgrade \
    && python3.13 -m pip install --upgrade pip setuptools wheel

# 设置工作目录
WORKDIR /workspace/unet

# 先装 PyTorch（从 PyPI 或清华源，走 pip 不走 docker hub）
RUN python3.13 -m pip install --no-cache-dir \
    torch==2.6.0 \
    torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

# 安装其他 Python 依赖
COPY requirements.txt .
RUN python3.13 -m pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 默认入口：训练
ENTRYPOINT ["python", "train.py"]
