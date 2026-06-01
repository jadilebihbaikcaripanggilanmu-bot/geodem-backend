# GeoDEM Interpolation API

Backend API untuk project GeoDEM Interpolation Lab.

## Status

Versi awal ini masih backend dummy untuk memastikan API bisa berjalan secara lokal dan online.

## Endpoints

- `/` : cek backend utama
- `/health` : cek status backend
- `/methods` : daftar metode interpolasi
- `/demo-statistics` : contoh statistik DEM/interpolasi

## Run Local

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Deployment

Backend ini akan dideploy ke Render sebagai FastAPI Web Service.