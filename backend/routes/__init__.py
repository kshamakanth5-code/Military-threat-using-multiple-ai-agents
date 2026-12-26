from backend.routes.analysis import create_router as create_analysis_router
from backend.routes.alerts import create_router as create_alert_router
from backend.routes.authentication import create_router as create_authentication_router
from backend.routes.system import create_router as create_system_router


def register_routes(app, handlers):
    for create_router in (
        create_system_router,
        create_authentication_router,
        create_analysis_router,
        create_alert_router,
    ):
        app.include_router(create_router(handlers))
