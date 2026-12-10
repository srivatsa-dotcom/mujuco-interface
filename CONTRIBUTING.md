# Contributing

Thanks for helping!

- The site is plain HTML and ES modules with no build step. three.js, fflate and MuJoCo come from jsDelivr.
- Put the logic that can be tested in [`js/robot.js`](js/robot.js). It must not touch the page. Keep page code in [`js/app.js`](js/app.js).
- Run `npm install` once, then `npm test` before every pull request. A new world or a URDF fix should come with a test in [`tests/robot.test.js`](tests/robot.test.js).
- Check your change in the browser with `python3 -m http.server`. Try the sample arm and rover, and a robot with meshes.
- Keep pull requests small, and describe what you checked.

By contributing you agree that your work is licensed under Apache-2.0.
