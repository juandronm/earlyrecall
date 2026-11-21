"""Database tables. One row per row of the NHTSA flat files, keyed by NHTSA's own row id.

`visible_date` is the day a row became public: the later of "received" and "added to file"
(NHTSA has ~18k complaints whose added date is before their received date). Every as-of read
filters on it, so the backtest cannot see a row before NHTSA published it.
"""

from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    SmallInteger,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "pk": "pk_%(table_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        }
    )


VISIBLE = "GREATEST(received_date, added_date)"


class Complaint(Base):
    __tablename__ = "complaints"

    # shortcut: CMPLID is NHTSA's per-row id; the file holds ~14k true duplicate complaints
    # under different CMPLIDs, deduplicate on (odino, component) in enrichment.
    cmplid: Mapped[str] = mapped_column(Text, primary_key=True)
    odino: Mapped[str] = mapped_column(Text, index=True)
    mfr_name: Mapped[str | None] = mapped_column(Text)
    make: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    model_year: Mapped[int | None] = mapped_column(SmallInteger)  # NULL when NHTSA says 9999
    component: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    fail_date: Mapped[date | None] = mapped_column(Date)
    received_date: Mapped[date] = mapped_column(Date)
    added_date: Mapped[date] = mapped_column(Date)
    visible_date: Mapped[date] = mapped_column(Date, Computed(VISIBLE, persisted=True), index=True)
    crash: Mapped[bool | None]
    fire: Mapped[bool | None]
    injured: Mapped[int | None] = mapped_column(SmallInteger)
    deaths: Mapped[int | None] = mapped_column(SmallInteger)
    miles: Mapped[int | None]
    vin: Mapped[str | None] = mapped_column(Text)  # NHTSA publishes only the first 11 chars
    state: Mapped[str | None] = mapped_column(Text)
    complaint_type: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index(None, "make", "model", "model_year"),)


class Recall(Base):
    """One row per campaign x vehicle x component, as in FLAT_RCL. Campaign fields repeat."""

    __tablename__ = "recalls"

    record_id: Mapped[int] = mapped_column(primary_key=True)
    campaign_no: Mapped[str] = mapped_column(Text, index=True)
    make: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    model_year: Mapped[int | None] = mapped_column(SmallInteger)
    component: Mapped[str | None] = mapped_column(Text)
    mfr_name: Mapped[str | None] = mapped_column(Text)
    recall_type: Mapped[str | None] = mapped_column(Text)
    potentially_affected: Mapped[int | None]
    influenced_by: Mapped[str | None] = mapped_column(Text)
    received_date: Mapped[date] = mapped_column(Date)  # RCDATE: Part 573 report received
    added_date: Mapped[date | None] = mapped_column(Date)
    visible_date: Mapped[date] = mapped_column(Date, Computed(VISIBLE, persisted=True), index=True)
    defect_summary: Mapped[str | None] = mapped_column(Text)
    consequence: Mapped[str | None] = mapped_column(Text)
    corrective_action: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index(None, "make", "model", "model_year"),)


class IngestRun(Base):
    __tablename__ = "ingest_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    watermark: Mapped[date | None] = mapped_column(Date)  # max added_date loaded so far
    rows_added: Mapped[int] = mapped_column(server_default="0")
    status: Mapped[str] = mapped_column(Text, server_default="running")


EMBED_DIM = 1024  # bge-m3


class ComplaintEnrichment(Base):
    """Model outputs for one complaint (odino), filled in step by step; NULL means not done yet.

    Keyed by odino, not cmplid: a complaint has one row per component in `complaints`, all
    with the same description, so it is embedded and labeled once.
    """

    __tablename__ = "complaint_enrichment"

    odino: Mapped[str] = mapped_column(Text, primary_key=True)
    components: Mapped[list[str] | None] = mapped_column(ARRAY(Text))  # predicted, canonical
    severity: Mapped[list[str] | None] = mapped_column(ARRAY(Text))  # crash/fire/injury/death
    entities: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    embedding: Mapped[Any] = mapped_column(HALFVEC(EMBED_DIM), nullable=True)
    tsv: Mapped[Any] = mapped_column(TSVECTOR, nullable=True)  # english, from the description
    model_versions: Mapped[dict[str, str]] = mapped_column(JSONB, server_default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index(
            None,
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
        Index(None, "tsv", postgresql_using="gin"),
    )


class Cluster(Base):
    """One candidate defect: similar complaints within one make / model / component.

    Holds only the latest build (`earlyrecall cluster` replaces every row). The backtest builds
    its own clusters in memory per as-of date and never reads these tables.
    """

    __tablename__ = "clusters"

    id: Mapped[int] = mapped_column(primary_key=True)
    make: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    component: Mapped[str] = mapped_column(Text)
    label: Mapped[str] = mapped_column(Text)  # top terms, e.g. "pedal / floor / brakes"
    size: Mapped[int]
    as_of: Mapped[date] = mapped_column(Date)
    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (Index(None, "make", "model", "component"),)


class ClusterMember(Base):
    """Complaint -> cluster. A complaint with two components can sit in two clusters."""

    __tablename__ = "cluster_members"

    cluster_id: Mapped[int] = mapped_column(
        ForeignKey("clusters.id", ondelete="CASCADE"), primary_key=True
    )
    odino: Mapped[str] = mapped_column(Text, primary_key=True, index=True)
