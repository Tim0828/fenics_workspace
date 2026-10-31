# Pin by digest once known: docker image inspect --format '{{index .RepoDigests 0}}' steinkfstoter/adt:latest
FROM docker.io/steinkfstoter/adt:latest

USER root
COPY requirements.txt /tmp/requirements.txt
RUN /dolfinx-env/bin/python -m pip install --no-cache-dir -r /tmp/requirements.txt
USER ubuntu
