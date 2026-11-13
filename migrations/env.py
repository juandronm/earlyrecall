from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from earlyrecall.config import Settings
from earlyrecall.db import Base

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name)

url = Settings().database_url

if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with create_engine(url, poolclass=pool.NullPool).connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
