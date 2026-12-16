import { useEffect, useState } from 'react';
import { Github, Star } from 'lucide-react';

// Shown until GitHub answers, and if it doesn't (its API allows 60 requests an hour per visitor).
const FALLBACK = 1800;

const format = (n: number) => (n < 1000 ? String(n) : `${Math.floor(n / 100) / 10}k`);

const GithubStars = () => {
  const [stars, setStars] = useState(FALLBACK);
  useEffect(() => {
    fetch('https://api.github.com/repos/Roy3838/Observer')
      .then(res => res.json())
      .then(data => { if (typeof data.stargazers_count === 'number') setStars(data.stargazers_count); })
      .catch(() => { /* keep the fallback */ });
  }, []);
  return (
    <a
      href="https://github.com/Roy3838/Observer"
      aria-label={`Observer on GitHub, ${format(stars)} stars`}
      className="flex items-center gap-2 hover:text-neutral-500 transition-colors"
    >
      <Github className="w-5 h-5" />
      <span className="flex items-center gap-1 tabular-nums"><Star className="w-3.5 h-3.5 fill-current" />{format(stars)}</span>
    </a>
  );
};

export default GithubStars;
