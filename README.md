# YANI v2 — Storefront Asset CDN

Public static assets & Colab 4K pipeline for the **YANI Opera Suit v2.0** visual storefront.
Served with open CORS via jsDelivr:

``
https://cdn.jsdelivr.net/gh/youarenewimpact13-droid/yani-v2-assets@main/assets
``

## Structure
- `assets/` — Web-optimized WebP cutouts, 16 macro plates, suit looks, SVG brand marks, and H.264 FastStart videos (`intro-opera-desktop.mp4`, `intro-opera-mobile.mp4`, `campaign-hero.mp4`)
- `assets-raw/` — Source PNGs/SVGs for the Google Colab GPU pipeline
- `colab/` — `spandrel`-based 4K pipeline (`BiRefNet` + `Real-ESRGAN 4x` + `Depth Anything V2 Large`)
