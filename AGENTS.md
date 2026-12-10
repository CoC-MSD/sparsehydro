style guide: 
ELEGANT, minimal, beautiful and pythonic, concise and high-level whenever possible

Rule #1: MINIMAL. get the job done in as few lines as possible. No unnecessary functions or levels of abstraction. 
Rule #2: Handle edge cases elegantly. Avoid hardcoding whenever possible And tuck away complexity into lower levels if absolutely necessary.
Rule #3: Elegant! Code style should be beautiful and pythonic, and above all, readable! the fewest lines of code, and fewest levels of complexity helps out here. clean architecture, clean style.

when making changes, make the edits minimal and surgical!

reuse whatever primitives we have inside this repo where possible. Don't reinvent the wheel on anything. heavy on inheritance

philosophy: hydrologic methods and optimization algs are two fungible things, can be swapped out and experience/api is as identical as possible. if u implement something for one method or optimization alg, needs to be a standardized primitive that can be reused for all (where possible).

keep experiments and clutter OUT OF THE REPOSITORY. Create new folders in the parent dir as needed.