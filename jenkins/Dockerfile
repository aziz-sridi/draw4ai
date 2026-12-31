# Jenkins controller able to run the Jenkinsfile: python3 + venv, docker CLI
# (talks to the host's Docker through the mounted socket) and the plugins used.
FROM jenkins/jenkins:lts-jdk21

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv docker-cli \
 && rm -rf /var/lib/apt/lists/*
USER jenkins

RUN jenkins-plugin-cli --plugins git github workflow-aggregator credentials-binding junit
