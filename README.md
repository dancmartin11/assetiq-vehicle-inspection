# AssetIQ: Intelligent Vehicle Inspection System

AssetIQ is a computer vision project for vehicle condition inspections. It will turn an exterior walk-around video into a draft report with one entry per distinct visible finding and a representative frame for review.

The same report can support lease-return inspections, insurance evidence review, and used-car condition disclosures.

## First experiment

Evaluate whether tracking reduces duplicate report entries while preserving the number of distinct defects found. Feed the same saved detections to a bounding-box overlap baseline and ByteTrack. On held-out videos, count duplicate entries, missed defects, false findings, and cases where two defects are merged into one entry.

Use a manual inspection checklist as the workflow baseline. Compare the time required to produce a verified report at comparable quality.

## Status

Project setup is underway. Data sources and access requirements are documented in [data/README.md](data/README.md).

A later milestone will evaluate market-specific repair-cost ranges against matched quotes or invoices.