// Same chain as .github/workflows/ci.yml: install -> CI training -> tests ->
// image build -> push to GHCR (develop only). Triggered by a GitHub webhook
// (http://<jenkins>/github-webhook/, "Just the push event").
// Needs: python3 + venv and the docker CLI on the agent (see jenkins/), and a
// "Username with password" credential `ghcr` = GitHub user + PAT (write:packages).
pipeline {
    agent any

    triggers { githubPush() }

    environment {
        IMAGE = 'ghcr.io/aziz-sridi/draw4ai'
        CI = 'true'
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
    }

    stages {
        stage('Install') {
            steps {
                sh '''
                    python3 -m venv .venv
                    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
                    .venv/bin/pip install -q -r requirements-dev.txt
                '''
            }
        }

        stage('CI dataset') {
            steps {
                sh '[ -f data/quickdraw_ci/X.npy ] || .venv/bin/python data/download_data.py --per-class 200 --out data/quickdraw_ci'
            }
        }

        stage('Train in the CI') {
            steps {
                sh '.venv/bin/python ci/entrainer_ci.py'
            }
        }

        stage('Tests') {
            steps {
                sh '.venv/bin/pytest -v --junitxml=reports/pytest.xml'
            }
            post {
                always { junit 'reports/pytest.xml' }
            }
        }

        stage('Build image') {
            steps {
                script { env.TAG = "sha-${env.GIT_COMMIT.take(7)}" }
                sh 'docker build -f docker/Dockerfile -t $IMAGE:$TAG .'
            }
        }

        stage('Push to GHCR') {
            when {
                expression { env.BRANCH_NAME == 'develop' || env.GIT_BRANCH == 'origin/develop' }
            }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr',
                        usernameVariable: 'GHCR_USER', passwordVariable: 'GHCR_TOKEN')]) {
                    sh '''
                        echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
                        docker tag $IMAGE:$TAG $IMAGE:latest
                        docker push $IMAGE:$TAG
                        docker push $IMAGE:latest
                    '''
                }
            }
        }
    }

    post {
        always { sh 'docker logout ghcr.io || true' }
    }
}
