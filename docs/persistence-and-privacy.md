# Persistence and privacy

Image Telephone is local-first, not offline-only. Source and generated files are stored below `data`, while SQLite stores run, step, artifact, and telemetry metadata. Images submitted for generation are sent to OpenAI and are subject to the configured OpenAI account and API data controls.

Managed storage uses generated artifact IDs under `sources`, `generated`, and `temporary`. User filenames are display metadata only. Root-confined path resolution prevents traversal, and API responses expose content URLs instead of absolute paths.

`OPENAI_API_KEY` may be supplied through the environment. A browser-entered key is held in React memory, sent once in a request header, used to construct an SDK client, and discarded. It is not stored in localStorage, sessionStorage, SQLite, artifact metadata, responses, or application logs.

The browser stores only the theme in localStorage and the active run ID in sessionStorage. Delete the local `data` contents to remove saved runs and artifacts; automated cleanup controls are deferred.
