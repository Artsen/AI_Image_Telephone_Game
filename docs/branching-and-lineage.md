# Branching and lineage

Every run has a stable `lineageId`. A branch copies its selected source into independently managed storage and snapshots the parent ID/name, source artifact, step index, label, and creation time. Child generation and deletion are independent.

Lineage-path projection identifies each transition without duplicating copied source bytes. Export overlays and manifests consume these boundaries. Deleting a parent preserves descendant snapshots and completed exports; active exports referencing any parent artifact must complete or be canceled first.
