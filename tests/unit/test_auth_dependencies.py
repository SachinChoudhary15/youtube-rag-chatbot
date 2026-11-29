



from datetime import timedelta

import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from app.dependencies import get_current_user
from app.core.security import create_access_token
from app.db.models import User


from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.security import hash_password
from app.db.base import Base
from app.db.session import get_db

app = FastAPI()


@app.get("/protected")
def protected_route(user: User = Depends(get_current_user)):
    return {
        "id": user.id,
        "email": user.email,
    }


client = TestClient(app)


def test_missing_token():
    response = client.get("/protected")

    assert response.status_code == 401


def test_invalid_token():
    response = client.get(
        "/protected",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401


def test_expired_token():
    token = create_access_token(
        user_id=1,
        expires_delta=timedelta(seconds=-1),
    )

    response = client.get(
        "/protected",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401



@pytest.fixture
def auth_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_valid_token(auth_client):
    test_client, TestingSessionLocal = auth_client

    db = TestingSessionLocal()
    user = User(
        email="active@example.com",
        hashed_password=hash_password("StrongPass123!"),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    user_id = user.id
    db.close()

    token = create_access_token(user_id=user_id)

    response = test_client.get(
        "/protected",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["email"] == "active@example.com"


def test_inactive_user_token(auth_client):
    test_client, TestingSessionLocal = auth_client

    db = TestingSessionLocal()
    user = User(
        email="inactive@example.com",
        hashed_password=hash_password("StrongPass123!"),
        is_active=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    user_id = user.id
    db.close()

    token = create_access_token(user_id=user_id)

    response = test_client.get(
        "/protected",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401