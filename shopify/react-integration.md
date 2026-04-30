# React Integration (Lifestyle Entertainment Storefront)

Use these backend APIs from your React storefront:

- `GET /api/lifestyle/brand`
- `GET /api/lifestyle/products`

## Example: Vite React component

```jsx
import { useEffect, useState } from "react";

const API_BASE = "http://localhost:8080";

export default function LifestyleStorefront() {
  const [brand, setBrand] = useState(null);
  const [products, setProducts] = useState([]);

  useEffect(() => {
    const load = async () => {
      const [brandRes, productsRes] = await Promise.all([
        fetch(`${API_BASE}/api/lifestyle/brand`),
        fetch(`${API_BASE}/api/lifestyle/products`),
      ]);

      const brandJson = await brandRes.json();
      const productsJson = await productsRes.json();

      setBrand(brandJson);
      setProducts(productsJson.items || []);
    };

    load();
  }, []);

  if (!brand) return <p>Loading...</p>;

  return (
    <main style={{ background: brand.colors.background, color: "white", minHeight: "100vh", padding: 24 }}>
      <h1>{brand.hero_title}</h1>
      <p>{brand.hero_subtitle}</p>
      <section style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 16 }}>
        {products.map((p) => (
          <article key={p.handle} style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
            <h3>{p.title}</h3>
            <p>${p.price}</p>
            <small>SKU: {p.sku}</small>
          </article>
        ))}
      </section>
    </main>
  );
}
```

## Local dev notes

- Run FastAPI on `http://localhost:8080`.
- Run React on `http://localhost:5173` (Vite) or `http://localhost:3000` (CRA).
- CORS for these local ports is already enabled in `main.py`.
