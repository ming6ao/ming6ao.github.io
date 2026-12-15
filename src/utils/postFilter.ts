import type { CollectionEntry } from "astro:content";
import config from "@/config";

type Post = CollectionEntry<"posts">;

/**
 * A post is due when its publish time has passed. In dev, treat every post as
 * due so that authoring is easy.
 */
function isDue({ data }: Post) {
  if (import.meta.env.DEV) {
    return true;
  }
  return (
    Date.now() >
    new Date(data.pubDatetime).getTime() - config.posts.scheduledPostMargin
  );
}

/** Only published posts are built and listed. */
export function postFilter(post: Post) {
  return post.data.status !== "draft" && isDue(post);
}
