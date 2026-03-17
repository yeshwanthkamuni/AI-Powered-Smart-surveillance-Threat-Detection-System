import os
import sys
# Add backend to path
sys.path.append(os.getcwd())
from database.db import SessionLocal
from models import models

db = SessionLocal()
if db.query(models.Camera).count() == 0:
    print("Seeding cameras...")
    # Using a dummy URL for now, the processor will try to open it and just log if fails if skip_frames logic is on
    # But let's use something that might exist or just a random one.
    c1 = models.Camera(name="Main Entrance", url="rtsp://demo", ai_modules="person,vehicle,face", status="active")
    db.add(c1)
    db.commit()
    print("Done.")
else:
    print("Cameras already exist.")
db.close()
