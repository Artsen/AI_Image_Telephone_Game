# Foundation implementation plan

## Assumptions

- The application is a trusted, single-user local tool; no account system is required.
- `gpt-image-2` is the recommended image editing model and capability details remain backend-owned.
- A synchronous generation request is sufficient for one step; the run and step model is ready for an asynchronous job boundary later.
- SQLite and the managed `data` directory are authoritative across browser and application restarts.
- Browser-entered API keys are temporary request credentials and are never durable state.

## Delivery sequence

1. Preserve the Streamlit implementation and establish the v2 branch.
2. Add public contracts, storage, SQLite repositories, provider adapter, and FastAPI routes.
3. Add the React workspace, validated client, reusable primitives, responsive themes, and history reopening.
4. Add backend, frontend, and browser test coverage plus cross-platform development commands.
5. Run the repository check, review desktop/mobile screenshots, and publish a focused draft pull request.
