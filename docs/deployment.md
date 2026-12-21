# Deployment assessment

## Status

There is no deployed service or public demo URL yet. The checked-in Compose
stack expects three stateful/local services: the FastAPI app, Qdrant, and
Ollama. Docker is unavailable on the development machine, and no deployment
provider has been selected or authenticated.

## Verified no-cost constraints

- [Render free web services](https://render.com/docs/free) get a public
  `onrender.com` address and spin down after 15 minutes without traffic, but
  their filesystem is ephemeral. SQLite data is lost on spin-down, restart, or
  redeploy, and free web services cannot attach persistent disks.
- Render's [web-service documentation](https://render.com/docs/web-services)
  confirms that Docker images can be deployed, but the free service limits
  still apply. The current Compose stack cannot be treated as durable there.
- [Qdrant Cloud pricing](https://qdrant.tech/pricing/) currently lists a free
  tier with 0.5 vCPU, 1 GB RAM, and 4 GB disk. This supplies a vector database,
  not the application's SQLite catalog or LLM.
- [Hugging Face Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
  says free CPU hardware exists, but creating compute-backed Docker or Gradio
  Spaces requires a paid plan. It is not a verified no-card Docker option.
- A cloud LLM could replace self-hosted Ollama, but this sends user questions
  and retrieved document excerpts outside the app. For example, Google's
  [Gemini API unpaid-service terms](https://ai.google.dev/gemini-api/terms#data-use-unpaid)
  permit submitted content and generated responses to be used to improve
  products; human reviewers may process them, and the terms say not to submit
  sensitive, confidential, or personal information.

## Decision needed before a public demo

The current app is not safe to silently point at an unpaid cloud model for
arbitrary public uploads. A zero-budget hosted demo would require either:

1. explicit approval to add a hosted model provider, disclose the provider's
   unpaid data handling to users, warn against sensitive uploads, and accept
   model/API rate limits; or
2. a user-provided machine or host that can run Ollama and persistent storage.

Even with model-provider approval, durable deployment needs a persistent catalog
design. Render free storage is not durable, and Qdrant alone does not replace
the current SQLite catalog. No account, endpoint, or secret has been configured.

## Access and secrets required if proceeding

- A GitHub sign-in through the normal Git Credential Manager flow to push the
  repository and enable its Actions workflow.
- A hosting account and login flow. Render is a possible sleeping demo host,
  but its SQLite persistence limitation must be addressed first.
- If an external model is approved: the provider's API key, entered only into
  the host's secret manager, never committed or pasted into chat.
- A generated production `API_KEYS` value with at least 32 characters. It is
  app authentication, distinct from a model-provider key.
- If using Qdrant Cloud: its endpoint and API key, stored as host secrets.

No login/password or API key should be sent in this repository or conversation.
