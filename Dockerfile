FROM python:3.11-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TERM=xterm-256color \
    CLICOLOR=1 \
    LS_COLORS="di=1;34:ln=1;36:so=1;35:pi=1;33:ex=1;32:bd=1;33:cd=1;33:su=1;37;41:sg=1;30;43:tw=1;30;42:ow=1;34;42"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        git \
        latexmk \
        make \
        unzip \
        zip \
        texlive-bibtex-extra \
        texlive-fonts-recommended \
        texlive-latex-extra \
        texlive-latex-recommended \
        texlive-plain-generic \
    && rm -rf /var/lib/apt/lists/*

RUN printf '%s\n' \
    "alias ls='ls --color=auto'" \
    "alias ll='ls -lah --color=auto'" \
    "alias la='ls -A --color=auto'" \
    "export CLICOLOR=1" \
    "export LS_COLORS=\"${LS_COLORS}\"" \
    >> /etc/bash.bashrc

# OneKE for Stage 3 event extraction, pinned. It lives in /opt so the /app bind
# mount does not hide it and it can never be swept into a commit. vllm and
# bitsandbytes need CUDA and are skipped; torch comes from the CPU index so no
# CUDA wheels are pulled. The model itself runs in Ollama on the host.
ARG ONEKE_COMMIT=55f701a5d99d76bbad092bd2552d45a82199e516
RUN git clone https://github.com/zjunlp/OneKE.git /opt/OneKE \
    && git -C /opt/OneKE checkout --quiet ${ONEKE_COMMIT} \
    && grep -vE '^(vllm|bitsandbytes|torch|torchvision)==' /opt/OneKE/requirements.txt > /tmp/oneke-requirements.txt \
    && pip install --upgrade pip \
    && pip install --no-cache-dir torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/oneke-requirements.txt \
    && python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

ENV ONEKE_HOME=/opt/OneKE \
    ONEKE_COMMIT=${ONEKE_COMMIT} \
    ONEKE_BASE_URL=http://host.docker.internal:11434/v1

COPY requirements.txt ./

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["bash"]
