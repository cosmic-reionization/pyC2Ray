Releasing
=========

This page is for the maintainers of ``pyc2ray``. Publishing a GitHub release also publishes the same version on `PyPI <https://pypi.org/project/pyc2ray/>`_: the workflow ``.github/workflows/publish.yml`` does it with trusted publishing, without a token.

Steps
-----

1. **Set the new version in a pull request.** Choose the number (z for bug fixes, y for new features, x for breaking changes in x.y.z) and edit the version line in ``meson.build``, the only place it is set:

   .. code-block:: text

        version: '1.0.1',

   Merge the pull request into ``main``.

2. **Publish a GitHub release on** ``main``, with the tag ``v`` plus the version. Either on GitHub (*Releases → Draft a new release*, tag ``v1.0.1``, target ``main``, release notes, *Publish release*), or with the GitHub CLI:

   .. code-block:: bash

        gh release create v1.0.1 --target main --title "pyC2Ray 1.0.1" --notes "..."

   A draft release doesn't start the workflow; it starts when the release is published.

3. **The workflow does the rest**, in about a minute (*Actions → Publish to PyPI* on GitHub): it checks that the tag matches the version in ``meson.build``, builds the source distribution, attaches it to the GitHub release and uploads it to PyPI. Then check https://pypi.org/project/pyc2ray/.

If something goes wrong
-----------------------

- **Tag and version don't match:** the workflow stops before uploading anything. Delete the release and its tag, fix the version or the tag, and publish again.
- **Another failure before the PyPI upload:** fix it, then run the workflow again by hand (*Actions → Publish to PyPI → Run workflow*, with the tag). Move the tag first only if the fix changed files.
- **A version already on PyPI can't be replaced,** not even after deleting it there. Any further fix needs a new version.
