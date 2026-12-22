# redb 2 to redb 4 migration

EidosDB moved from redb 2.6.3, which created file-format v2 databases by
default, to redb 4.1.0, which only opens file-format v3 databases. It now uses
redb 5, which keeps file format v3: see [redb 4 to redb 5](#redb-4-to-redb-5).
The upgrade behavior below applies to v2 databases opened by either version.

## Upgrade behavior

Opening an existing EidosDB store is an in-place, one-time migration:

1. EidosDB first tries to open each `.redb` file with redb 4.
2. If redb reports file format v2, the compatibility bridge opens that file
   with the pinned redb 2.6.3 migration library and calls `Database::upgrade()`.
3. The file is closed and reopened with redb 4 before any EidosDB operation
   continues.

New databases are created directly in file format v3. An automated test creates
a real v2 database, migrates it, and verifies its row through redb 4.

## Operational guidance

- Back up the store directory before starting the first upgraded process.
- Stop every process using the store. redb requires exclusive write access for
  the migration.
- Start one upgraded process and let it open every collection before resuming
  normal traffic.
- Do not roll back to an EidosDB binary backed by redb 2 after the migration.
  redb 2 does not generally support databases already written by redb 4.

The migration can be blocked by redb persistent savepoints. EidosDB does not
create those savepoints, but if an external tool added one, opening fails with
the original redb migration error and the operator must remove the savepoint
with a redb 2.6-compatible tool before retrying.

EidosDB stores only string, byte-slice, and integer redb keys and values. It
does not use the variable-width tuple encoding changed by redb file format v3,
so no EidosDB row-schema conversion is required.

## redb 4 to redb 5

redb 5 keeps file format v3, so a database written through redb 4 opens without
a migration step. redb 5 changes the encoding of `Option<&str>`,
`Option<String>`, `Option<bool>` and `Option<char>`. EidosDB tables use none of
these types, so existing rows are read unchanged.
