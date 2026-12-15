import type { CollectionEntry } from "astro:content";
import { postFilter } from "./postFilter";

type Post = CollectionEntry<"posts">;

/** Sorts posts by "last updated" descending. */
function byLastUpdated(a: Post, b: Post) {
  const time = (post: Post) =>
    new Date(post.data.modDatetime ?? post.data.pubDatetime).getTime();
  return time(b) - time(a);
}

/** Published posts, sorted by "last updated" descending. */
export function getSortedPosts(posts: Post[]) {
  return posts.filter(postFilter).sort(byLastUpdated);
}
