# Sandbox for generated training code. Build: DOCKER_BUILDKIT=0 docker build -t rlab-sandbox:3 sandbox
# The learner UID (65534) sees numpy and the standard library only. Gymnasium and its pure-Python
# dependencies live in /opt/trusted, readable only by the env-server UID (1000).
FROM python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1
RUN pip install --no-cache-dir --only-binary=:all: numpy==2.4.6 \
 && pip install --no-cache-dir --only-binary=:all: --no-deps --target /opt/trusted \
        gymnasium==1.2.3 cloudpickle==3.1.3 farama-notifications==0.0.6 typing-extensions==4.16.0 \
 && chown -R 1000:1000 /opt/trusted && chmod 0700 /opt/trusted && rm -rf /root/.cache
COPY supervisor.py envserver.py learner.py /opt/rlab/
# COPY keeps the build context's modes: under umask 077 the scripts were root-only 0600 and the unprivileged env server
# and learner could not open them (review 3, I9). Fix the modes here instead of trusting the checkout.
RUN chmod 0755 /opt/rlab && chmod 0644 /opt/rlab/supervisor.py /opt/rlab/envserver.py /opt/rlab/learner.py
WORKDIR /tmp
CMD ["python", "-IBu", "/opt/rlab/supervisor.py"]
