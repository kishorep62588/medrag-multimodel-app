"""SQLite tables: the case library and a log of analyses. SQLite is the source of truth; FAISS is rebuilt from it."""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class Case(Base):
    """One library case: a (de-identified) image, its report and labels. Its id is also the FAISS vector id."""
    __tablename__ = "cases"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)      # your own reference, e.g. SYN-001
    diagnosis: Mapped[str] = mapped_column(String(64), index=True)
    sequence: Mapped[str] = mapped_column(String(32), default="Other")
    modality: Mapped[str] = mapped_column(String(32), default="MRI")
    body_part: Mapped[str] = mapped_column(String(64), default="Brain")
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sex: Mapped[str | None] = mapped_column(String(8), nullable=True)
    location: Mapped[str | None] = mapped_column(String(128), nullable=True)
    size_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    report: Mapped[str] = mapped_column(Text, default="")
    image_path: Mapped[str] = mapped_column(String(255))                           # relative to DATA_DIR
    synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    def to_dict(self):
        return {"id": self.id, "case_id": self.case_id, "diagnosis": self.diagnosis, "sequence": self.sequence,
                "modality": self.modality, "body_part": self.body_part, "age": self.age, "sex": self.sex,
                "location": self.location, "size_mm": self.size_mm, "report": self.report,
                "image_url": f"/files/{self.image_path}", "synthetic": self.synthetic,
                "created_at": self.created_at.isoformat() if self.created_at else None}


class Analysis(Base):
    """What was asked, what came back. Lets the UI show a history and lets you audit answers."""
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    question: Mapped[str] = mapped_column(Text, default="")
    query_image: Mapped[str | None] = mapped_column(String(255), nullable=True)
    query_caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer: Mapped[str] = mapped_column(Text, default="")
    results: Mapped[list] = mapped_column(JSON, default=list)
    llm: Mapped[str] = mapped_column(String(64), default="")

    def to_dict(self):
        return {"id": self.id, "created_at": self.created_at.isoformat(), "question": self.question,
                "query_image_url": f"/files/{self.query_image}" if self.query_image else None,
                "query_caption": self.query_caption, "answer": self.answer, "results": self.results, "llm": self.llm}


_engine = None
SessionLocal = sessionmaker(autoflush=False, expire_on_commit=False)


def init_db():
    global _engine
    settings.ensure_dirs()
    _engine = create_engine(settings.db_url, connect_args={"check_same_thread": False})
    SessionLocal.configure(bind=_engine)
    Base.metadata.create_all(_engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
