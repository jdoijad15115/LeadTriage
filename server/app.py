from openenv.core.env_server import create_app
import uvicorn
from models import DrugAction, DrugObservation, DrugState
from server.environment import DrugDiscoveryEnvironment, get_episode_grade, get_latest_state

# Pass the CLASS as factory — NOT an instance
app = create_app(DrugDiscoveryEnvironment, DrugAction, DrugObservation)


def _remove_route(path: str, method: str) -> None:
    app.router.routes = [
        route
        for route in app.router.routes
        if not (
            getattr(route, "path", None) == path
            and method in getattr(route, "methods", set())
        )
    ]


_remove_route("/state", "GET")

# /health must return 200 — contest validator pings this
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/grade/{episode_id}")
def grade(episode_id: str):
    data = get_episode_grade(episode_id)
    if data is None:
        return {"error": "episode_not_found", "episode_id": episode_id}
    return data


@app.get("/state", response_model=DrugState)
def state():
    return get_latest_state()


def main() -> None:
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860, workers=1)


if __name__ == "__main__":
    main()
