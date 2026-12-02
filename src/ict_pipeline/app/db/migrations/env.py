"""Run packaged migrations on the CLI's explicit SQLite transaction."""

from alembic import context

from ict_pipeline.app.db.models import metadata

connection = context.config.attributes["connection"]
context.configure(connection=connection, target_metadata=metadata, render_as_batch=True,
                  transactional_ddl=True)
with context.begin_transaction():
    context.run_migrations()
