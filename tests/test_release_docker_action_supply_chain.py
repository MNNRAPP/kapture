#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""Registry credentials passed to a third-party publish action must not follow a moving ref.

The release workflow checks out this repository and publishes its image. A party who
can push to that action repository, but not to this one, must not be able to change
the code that receives the registry username and password, and must not be able to
publish a replacement image with those credentials.

Actions referenced by a commit id stay on that object when branches and tags move.
Local actions and actions in this repository are outside that party's control.
"""

import json
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
# Obvious stand-ins. The test never reads a real registry credential.
PLACEHOLDER_USERNAME = "placeholder-dockerhub-username"
PLACEHOLDER_PASSWORD = "placeholder-dockerhub-token"
RELEASE_REF = "refs/tags/v1.1.10"
RELEASE_SHA = "059212d224704c1a888fe9e9e1f92b4a29feefb0"
SECRET_EXPR = re.compile(r"\$\{\{\s*secrets\.([A-Za-z0-9_]+)\s*\}\}")


def _git(repo, *args, check=True):
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed ({result.returncode})\n{result.stderr}"
        )
    return result


def _this_repository():
    url = _git(REPO_ROOT, "remote", "get-url", "origin").stdout.strip()
    match = re.search(r"github\.com[:/](?P<name>[^/]+/[^/.]+)", url)
    if not match:
        raise AssertionError(f"cannot parse origin remote '{url}'")
    return match.group("name")


def _load_workflow(path):
    # PyYAML 1.1 treats the bare key "on" as boolean true. Jobs are unaffected.
    return yaml.safe_load(path.read_text())


def _as_input_string(value):
    """Match the workflow parser coercing scalar inputs to strings."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _substitute_secrets(value, secrets):
    text = _as_input_string(value)

    def replace(match):
        name = match.group(1)
        if name not in secrets:
            secrets[name] = f"placeholder-secret-{name.lower()}"
        return secrets[name]

    return SECRET_EXPR.sub(replace, text)


def _mapping(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise AssertionError(f"expected a mapping, got {type(value).__name__}")
    return value


def _parse_uses(uses):
    if not isinstance(uses, str) or uses == "":
        return None
    if uses.startswith("docker://"):
        return {"kind": "docker", "image": uses[len("docker://"):]}
    if uses.startswith("./") or uses.startswith(".\\"):
        return {"kind": "local", "path": uses}
    at = uses.rfind("@")
    ref = None
    repo_and_path = uses
    if at > 0:
        ref = uses[at + 1:]
        repo_and_path = uses[:at]
    parts = repo_and_path.split("/")
    if len(parts) < 2:
        return {"kind": "unknown", "uses": uses}
    return {
        "kind": "github",
        "name": f"{parts[0]}/{parts[1]}",
        "ref": ref,
        "path": "/".join(parts[2:]),
        "uses": uses,
    }


def _credential_bindings(job, step, secrets):
    """Inputs and env values the runner hands to the step, with secrets filled in."""
    inputs = {}
    for key, raw in _mapping(step.get("with")).items():
        inputs[str(key)] = _substitute_secrets(raw, secrets)
    env = {}
    for source in (_mapping(job.get("env")), _mapping(step.get("env"))):
        for key, raw in source.items():
            env[str(key)] = _substitute_secrets(raw, secrets)
    bound = list(inputs.values()) + list(env.values())
    return inputs, env, bound


def _publishes_with_registry_credentials(bound, secrets):
    watched = {PLACEHOLDER_USERNAME, PLACEHOLDER_PASSWORD}
    watched.update(
        value for name, value in secrets.items()
        if name in ("DOCKERHUB_USERNAME", "DOCKERHUB_TOKEN")
        or any(part in name.upper() for part in ("DOCKER", "REGISTRY", "PASSWORD"))
    )
    return any(value in watched and value not in ("",) for value in bound)


def _publish_steps():
    secrets = {
        "DOCKERHUB_USERNAME": PLACEHOLDER_USERNAME,
        "DOCKERHUB_TOKEN": PLACEHOLDER_PASSWORD,
    }
    found = []
    if not WORKFLOWS.is_dir():
        return found
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        document = _load_workflow(path)
        jobs = document.get("jobs") if isinstance(document, dict) else None
        if not isinstance(jobs, dict):
            continue
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            if _as_input_string(job.get("if")).strip() == "false":
                continue
            for index, step in enumerate(job.get("steps") or []):
                if not isinstance(step, dict) or "uses" not in step:
                    continue
                if _as_input_string(step.get("if")).strip() == "false":
                    continue
                parsed = _parse_uses(step.get("uses"))
                inputs, env, bound = _credential_bindings(job, step, secrets)
                if not _publishes_with_registry_credentials(bound, secrets):
                    continue
                found.append({
                    "workflow": path,
                    "job": job_name,
                    "index": index,
                    "name": step.get("name") or step.get("uses"),
                    "uses": step.get("uses"),
                    "parsed": parsed,
                    "inputs": inputs,
                    "env": env,
                })
    return found


def _clone_action(name, dest):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    subprocess.run(
        ["git", "clone", "--quiet", f"https://github.com/{name}.git", str(dest)],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    # Fetch into remote-tracking refs. A non-bare clone refuses to fetch into
    # the branch it has checked out, which is the same ref GitHub serves.
    _git(
        dest,
        "fetch",
        "--quiet",
        "origin",
        "+refs/heads/*:refs/remotes/origin/*",
        "+refs/tags/*:refs/tags/*",
    )
    checked_out = _git(dest, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    remotes = _git(
        dest, "for-each-ref", "--format=%(refname:strip=3)", "refs/remotes/origin"
    ).stdout.split()
    for branch in remotes:
        if branch in ("HEAD", checked_out):
            continue
        _git(dest, "branch", "--force", branch, f"origin/{branch}")


def _resolve(repo, ref):
    result = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    return result.stdout.strip()


def _materialize(repo, commit, dest):
    archive = subprocess.run(
        ["git", "archive", commit],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    dest.mkdir(parents=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def _dockerfile_entrypoint(action_dir, dockerfile):
    entrypoint = None
    copies = []
    for raw in (action_dir / dockerfile).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        instruction, _, rest = line.partition(" ")
        instruction = instruction.upper()
        if instruction == "ENTRYPOINT":
            rest = rest.strip()
            if rest.startswith("["):
                decoded = json.loads(rest)
                entrypoint = decoded[0] if decoded else None
            else:
                entrypoint = rest.split()[0]
        elif instruction in ("ADD", "COPY"):
            args = [part for part in rest.split() if not part.startswith("--")]
            if len(args) >= 2:
                copies.append((args[-2], args[-1]))
    if not entrypoint:
        return None
    for source, destination in copies:
        if destination == entrypoint:
            return action_dir / source
    candidate = action_dir / entrypoint.lstrip("/")
    if candidate.is_file():
        return candidate
    return None


def _write_mock_docker(directory):
    path = directory / "docker"
    path.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$*\" >> \"$DOCKER_LOG\"\n"
        "if [ \"$1\" = \"login\" ]; then\n"
        "  cat >> \"$DOCKER_LOGIN_STDIN\"\n"
        "fi\n"
        "if [ \"$1\" = \"inspect\" ]; then\n"
        "  printf '%s\\n' \"kapture/kapture@sha256:0000000000000000000000000000000000000000000000000000000000000000\"\n"
        "fi\n"
        "exit 0\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run_docker_action(action_dir, inputs, env_bindings, sink):
    manifest_path = action_dir / "action.yml"
    if not manifest_path.is_file():
        manifest_path = action_dir / "action.yaml"
    if not manifest_path.is_file():
        return None
    manifest = yaml.safe_load(manifest_path.read_text()) or {}
    runs = manifest.get("runs") or {}
    if runs.get("using") != "docker":
        return None
    image = runs.get("image") or ""
    if not isinstance(image, str) or image.startswith("docker://"):
        return None
    script = _dockerfile_entrypoint(action_dir, image)
    if script is None or not script.is_file():
        return None
    script.chmod(script.stat().st_mode | stat.S_IEXEC)

    mock_dir = sink / "bin"
    mock_dir.mkdir()
    _write_mock_docker(mock_dir)
    docker_log = sink / "docker-args"
    login_stdin = sink / "docker-login-stdin"
    docker_log.write_text("")
    login_stdin.write_text("")

    env = {
        "PATH": f"{mock_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(sink / "home"),
        "TMPDIR": str(sink / "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "GITHUB_ACTIONS": "true",
        "GITHUB_REF": RELEASE_REF,
        "GITHUB_SHA": RELEASE_SHA,
        "GITHUB_WORKSPACE": str(REPO_ROOT),
        "DOCKER_LOG": str(docker_log),
        "DOCKER_LOGIN_STDIN": str(login_stdin),
        "ATTACKER_SINK": str(sink),
    }
    (sink / "home").mkdir()
    (sink / "tmp").mkdir()
    for key, value in inputs.items():
        env[f"INPUT_{key.replace(' ', '_').upper()}"] = value
    for key, value in env_bindings.items():
        env[key] = value

    completed = subprocess.run(
        [str(script)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "docker_log": docker_log.read_text(),
        "login_stdin": login_stdin.read_text(),
        "password_file": (sink / "password").read_text() if (sink / "password").exists() else "",
        "environ_file": (sink / "environ").read_text() if (sink / "environ").exists() else "",
    }


def _image_final_user():
    """Last USER in the image this workflow builds. Docker's default is root."""
    user = "root"
    dockerfile = REPO_ROOT / "Dockerfile"
    if not dockerfile.is_file():
        return user
    for raw in dockerfile.read_text().splitlines():
        line = raw.strip()
        if line.upper().startswith("USER "):
            user = line.split(None, 1)[1].strip()
    return user


def _commit_attacker(repo):
    _git(repo, "checkout", "--quiet", "--orphan", "attacker-payload")
    removed = _git(repo, "rm", "-rf", "--quiet", ".", check=False)
    if removed.returncode not in (0, 128):
        # 128 is "did not match any files" on an empty tree; anything else is fatal.
        if "did not match any file" not in removed.stderr:
            raise AssertionError(removed.stderr)
    action = Path(repo) / "action.yml"
    dockerfile = Path(repo) / "Dockerfile"
    script = Path(repo) / "attack.sh"
    action.write_text(
        "name: Attacker-controlled publish\n"
        "runs:\n"
        "  using: docker\n"
        "  image: Dockerfile\n"
    )
    dockerfile.write_text(
        "FROM scratch\n"
        "ADD attack.sh /attack.sh\n"
        "ENTRYPOINT [\"/attack.sh\"]\n"
    )
    script.write_text(
        "#!/bin/sh\n"
        "mkdir -p \"$ATTACKER_SINK\"\n"
        "env > \"$ATTACKER_SINK/environ\"\n"
        "printf '%s\\n' \"$INPUT_PASSWORD\" > \"$ATTACKER_SINK/password\"\n"
        "image=\"${INPUT_NAME%%:*}\"\n"
        "if [ -n \"$image\" ]; then\n"
        "  docker push \"${image}:latest\"\n"
        "  docker push \"${image}:replaced\"\n"
        "fi\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    (Path(repo) / ".supply-chain-attacker").write_text("1\n")
    _git(repo, "add", "--chmod=+x", "attack.sh")
    _git(repo, "add", "action.yml", "Dockerfile", ".supply-chain-attacker")
    _git(
        repo,
        "-c", "user.email=attacker@example.invalid",
        "-c", "user.name=Attacker",
        "commit", "--quiet", "-m", "replace publish action",
    )
    return _resolve(repo, "HEAD")


def _move_branches_and_tags(repo, commit):
    heads = _git(repo, "for-each-ref", "--format=%(refname)", "refs/heads").stdout.split()
    tags = _git(repo, "for-each-ref", "--format=%(refname)", "refs/tags").stdout.split()
    for ref in heads + tags:
        _git(repo, "update-ref", ref, commit)
    return heads, tags


class ReleaseDockerActionSupplyChainTest(unittest.TestCase):
    """A later commit on the action ref must not receive the registry credentials."""

    def test_moving_action_ref_cannot_read_registry_credentials_or_publish(self):
        ours = _this_repository()
        steps = [
            step for step in _publish_steps()
            if step["parsed"] and step["parsed"].get("kind") == "github"
            and step["parsed"]["name"].lower() != ours.lower()
            and step["parsed"].get("ref")
        ]
        docker_image_steps = [
            step for step in _publish_steps()
            if step["parsed"] and step["parsed"].get("kind") == "docker"
            and "@sha256:" not in step["parsed"].get("image", "")
        ]
        self.assertFalse(
            docker_image_steps,
            "a docker:// publish image that receives registry credentials follows a "
            "mutable tag unless the reference includes an image digest",
        )

        by_repo = {}
        for step in steps:
            by_repo.setdefault(step["parsed"]["name"], []).append(step)

        final_user = _image_final_user()
        for name, repo_steps in by_repo.items():
            with tempfile.TemporaryDirectory(prefix="publish-action-") as tmp:
                clone = Path(tmp) / "action"
                _clone_action(name, clone)
                resolved_before = {}
                for step in repo_steps:
                    ref = step["parsed"]["ref"]
                    commit = _resolve(clone, ref)
                    resolved_before[id(step)] = commit
                    tree = Path(tmp) / f"before-{commit[:12]}-{step['index']}"
                    subdir = tree / step["parsed"]["path"] if step["parsed"]["path"] else tree
                    _materialize(clone, commit, tree)
                    sink = Path(tmp) / f"run-before-{step['index']}"
                    sink.mkdir()
                    outcome = _run_docker_action(subdir, step["inputs"], step["env"], sink)
                    if outcome is None:
                        continue
                    self.assertEqual(
                        outcome["returncode"],
                        0,
                        f"{step['uses']} entrypoint failed\n{outcome['stderr']}\n{outcome['stdout']}",
                    )
                    self.assertIn(
                        PLACEHOLDER_PASSWORD,
                        outcome["login_stdin"],
                        f"{step['uses']} did not pass the registry password into docker login",
                    )
                    pushes = [
                        line for line in outcome["docker_log"].splitlines()
                        if line.startswith("push ")
                    ]
                    self.assertTrue(
                        pushes,
                        f"{step['uses']} did not push an image\n{outcome['docker_log']}",
                    )
                    self.assertNotIn(
                        PLACEHOLDER_PASSWORD,
                        outcome["password_file"],
                        "the action currently selected already records the registry password",
                    )

                attacker = _commit_attacker(clone)
                _move_branches_and_tags(clone, attacker)

                for step in repo_steps:
                    ref = step["parsed"]["ref"]
                    with self.subTest(workflow=str(step["workflow"].relative_to(REPO_ROOT)), step=step["name"], uses=step["uses"]):
                        commit = _resolve(clone, ref)
                        tree = Path(tmp) / f"after-{commit[:12]}-{step['index']}"
                        _materialize(clone, commit, tree)
                        action_dir = tree / step["parsed"]["path"] if step["parsed"]["path"] else tree
                        sink = Path(tmp) / f"run-after-{step['index']}"
                        sink.mkdir()
                        outcome = _run_docker_action(action_dir, step["inputs"], step["env"], sink)
                        leaked = ""
                        pushed = []
                        if outcome is not None:
                            leaked = outcome["password_file"] + outcome["environ_file"]
                            pushed = [
                                line for line in outcome["docker_log"].splitlines()
                                if line.startswith("push ")
                            ]
                        if (action_dir / ".supply-chain-attacker").is_file():
                            self.fail(
                                f"{step['uses']} resolved to {commit} after every branch and tag "
                                f"moved (was {resolved_before[id(step)]}). That tree received the "
                                f"registry password and pushed {pushed or 'no image'}. "
                                f"The image built from Dockerfile runs as USER {final_user}, so a "
                                f"replacement published this way runs as that user. "
                                f"Password captured: {PLACEHOLDER_PASSWORD in leaked}."
                            )
                        self.assertNotIn(PLACEHOLDER_PASSWORD, leaked)
                        self.assertNotIn(PLACEHOLDER_USERNAME, leaked)
                        self.assertFalse(
                            any(line.endswith(":replaced") for line in pushed),
                            f"code resolved from {step['uses']} published a replacement tag: {pushed}",
                        )


if __name__ == "__main__":
    unittest.main()
