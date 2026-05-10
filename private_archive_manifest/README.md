# Private Archive Manifest

This folder documents the private files needed to reproduce the final VN1Y study without redistributing licensed data publicly.

- `restricted_files_manifest.csv`: private paths, entry types, sizes, and hashes for key restricted files.
- `private_handover_manifest.csv`: relative paths, sizes, and checksums for private files currently present in this local handover folder.
- `public_file_inventory.csv`: inventory of the files included in this cleaned replication package.

Keep the raw Bloomberg panel, S&P Global Capital IQ workbook, processed panel, and full model outputs in a private cloud or local backup archive. The repository `.gitignore` excludes these files from public GitHub release. Do not commit those files unless the relevant data licenses explicitly allow redistribution.
