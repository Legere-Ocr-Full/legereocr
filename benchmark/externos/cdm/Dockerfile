# Evaluador oficial de OmniDocBench (1.6.0) con CDM, para Linux (WSL). Imagen propia legere-cdm:v1.
# Base oficial de Docker Hub; TeX Live / ImageMagick 7 / Ghostscript de los paquetes de Debian.
#   docker build -t legere-cdm:v1 benchmark/externos/cdm
FROM python:3.10-slim-trixie

ARG OMNI_COMMIT=f133a71e9e91c3621c7ce8994200a7b394a06eb3
ENV DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 LANG=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates ghostscript imagemagick \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-science \
        texlive-fonts-recommended latex-cjk-chinese latex-cjk-common latex-cjk-chinese-arphic-gkai00mp latex-cjk-chinese-arphic-bkai00mp \
        \
    && rm -rf /var/lib/apt/lists/*

# La política de ImageMagick bloquea PDF/PS (en Debian: `pattern="*"` en none + lista blanca); el CDM convierte
# PDF -> PNG con `magick`. Se añaden las reglas DESPUÉS de la lista blanca (la última que casa manda).
RUN for p in $(find /etc/ImageMagick-* -name policy.xml); do \
        sed -i 's#</policymap>#  <policy domain="coder" rights="read|write" pattern="{PDF,PS,EPS,XPS}" />\n</policymap>#' "$p"; \
    done; command -v magick

RUN git clone https://github.com/opendatalab/OmniDocBench.git /opt/omnieval \
    && git -C /opt/omnieval checkout ${OMNI_COMMIT} \
    && pip install --no-cache-dir -e /opt/omnieval

WORKDIR /opt/omnieval
