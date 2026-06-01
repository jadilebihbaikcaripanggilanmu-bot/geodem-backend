---
title: GeoDEM Interpolation API
emoji: 🌋
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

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

## Docker Run

```bash
docker build -t geodem-backend .
docker run -p 7860:7860 geodem-backend
```

## Deployment

Backend ini dideploy ke Hugging Face Spaces menggunakan Docker.