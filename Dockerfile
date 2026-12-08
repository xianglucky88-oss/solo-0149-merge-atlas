ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
WORKDIR /opt/merge-atlas
COPY mergeatlas/ mergeatlas/
COPY examples/ examples/
RUN python -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' && python -m compileall -q mergeatlas examples
CMD ["python", "-B", "-m", "examples"]
