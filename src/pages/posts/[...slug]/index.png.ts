import type { APIRoute } from "astro";
import { getCollection } from "astro:content";
import { getPostSlug } from "@/utils/getPostPaths";
import { renderOgImage } from "@/utils/ogImage";
import config from "@/config";

export async function getStaticPaths() {
  if (!config.features.dynamicOgImage) {
    return [];
  }

  const posts = await getCollection("posts").then(p =>
    p.filter(({ data }) => data.status !== "draft" && !data.ogImage)
  );

  return posts.map(post => ({
    params: { slug: getPostSlug(post.id, post.filePath) },
    props: post,
  }));
}

export const GET: APIRoute = async ({ props, url }) => {
  if (!config.features.dynamicOgImage) {
    return new Response(null, { status: 404, statusText: "Not found" });
  }

  const { data } = props;
  const date = new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: config.site.timezone,
  }).format(new Date(data.pubDatetime));
  const hostname = new URL(config.site.url).hostname;

  const png = await renderOgImage(
    {
      eyebrow: config.site.tagline,
      title: data.title,
      subtitle: data.description,
      footerLeft: `${data.author} · ${date}`,
      footerRight: hostname,
    },
    url
  );

  return new Response(new Uint8Array(png), {
    headers: { "Content-Type": "image/png" },
  });
};
