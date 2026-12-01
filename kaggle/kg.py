"""Kaggle CLI wrapper for this cloud session. Same arguments as `kaggle`.

  KAGGLE_USERNAME=<name> python kaggle/kg.py kernels push -p kaggle/build/<name>

Two differences from the stock CLI, both because the API token lives in the
network proxy and never in this process:
  - talks to www.kaggle.com/api (the host the token is saved for), not api.kaggle.com
  - skips the local token-introspection call, which sends the token in a request
    body where the proxy cannot substitute it; the username comes from the environment.
On a normal machine with a real KAGGLE_API_TOKEN, use the stock `kaggle` command.
"""
import os
import sys

from kagglesdk import kaggle_env

kaggle_env._env_to_endpoint[kaggle_env.KaggleEnv.PROD] = "https://www.kaggle.com/api"
os.environ.setdefault("KAGGLE_API_TOKEN", "proxy-injected")  # real token is added by the network proxy

from kaggle.api import kaggle_api_extended as kx  # noqa: E402

kx.KaggleApi._introspect_token = lambda self, token: os.environ["KAGGLE_USERNAME"]

from kaggle.cli import main  # noqa: E402

sys.argv[0] = "kaggle"
main()
