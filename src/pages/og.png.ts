import type { APIRoute } from "astro";
import { renderOgImage } from "@/utils/ogImage";
import config from "@/config";

export const GET: APIRoute = async ({ url }) => {
  const hostname = new URL(config.site.url).hostname;
  const png = await renderOgImage(
    {
      eyebrow: config.site.tagline,
      title: config.site.author,
      subtitle: config.site.description,
      footerLeft: `${config.site.author} · Blog`,
      footerRight: hostname,
    },
    url
  );

  return new Response(new Uint8Array(png), {
    headers: { "Content-Type": "image/png" },
  });
};
