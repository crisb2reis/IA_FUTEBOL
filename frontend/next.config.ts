import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  // Hides the Next.js dev overlay ("N Issues" badge) so the interface shows only app content.
  devIndicators: false,
};

export default nextConfig;
