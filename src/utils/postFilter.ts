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

/** Posts are built and listed while drafts stay visible with a Draft label. */
export function postFilter(post: Post) {
  return isDue(post);
}
